#! /bin/bash

set -eo pipefail

TARGET=""

MODEL=""
ENV_NAME=""
VENV_DIR=".venv"
PYTHON_VERSION="3.11.14"
# Set by --python; MUSA only defaults PYTHON_VERSION when it is unset.
USER_SET_PYTHON=0
LEROBOT_COMMIT="0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
TORCH_VERSION=""
SGLANG_VERSION=""
ENGINE=""
TRANSFORMERS_VERSION=""
XGRAMMAR_VERSION=""
PLATFORM="nvidia"
ROCM_VERSION=""
# Keep Ray's protobuf runtime and generated code compatible. Platforms with
# older TensorFlow builds also pin googleapis-common-protos here.
RAY_COMPAT_DEPS=("protobuf>=6.33.5,<7")
# ManiSkill and RoboTwin both run on SAPIEN, and RoboTwin's dependencies do not
# install it.
SAPIEN_SPEC="sapien==3.0.1; platform_system == 'Linux' and platform_machine == 'x86_64' and python_version < '3.14'"
# PEP 440 local-version segment (including the leading '+') that
# apply_torch_override appends to torch/torchvision/torchaudio overrides so uv
# is forced to fetch the platform-specific wheel instead of the bare PyPI one.
# Empty for nvidia (PyPI CUDA wheels match `==X.Y.Z` directly). Set by the
# per-platform configure_<platform> hooks.
PLATFORM_TORCH_STR=""
# URL of the platform-specific PyTorch wheel index. When non-empty,
# apply_torch_override injects [[tool.uv.index]] + [tool.uv.sources] blocks
# into pyproject.toml so `uv sync` resolves torch/torchvision/torchaudio from
# this index (UV_TORCH_BACKEND alone only affects `uv pip install` /  `uv add`).
PLATFORM_TORCH_INDEX=""
# "simple" for a PEP 503 index, "flat" for a plain wheel listing. Set to flat
# by apply_env_torch_source.
PLATFORM_TORCH_INDEX_FORMAT="simple"
# Package names routed through PLATFORM_TORCH_INDEX. Must include any transitive
# deps that only live on the platform-specific index (e.g. pytorch-triton-rocm
# for ROCm). Set per-platform by configure_<platform>.
PLATFORM_TORCH_PACKAGES=()
# torchvision and torchaudio versions paired with torch when the platform's
# index does not follow their usual numbering. Set by configure_amd.
PLATFORM_TORCHVISION_VERSION=""
PLATFORM_TORCHAUDIO_VERSION=""
# Lines appended to the venv's bin/activate by embodied installers (each is a
# full shell statement, e.g. `export VK_DRIVER_FILES=...`). Populated per-
# platform by configure_<platform>; other targets ignore the array.
PLATFORM_VENV_EXPORTS=()
# Whether the platform supports flash-attn at all. When 0, install_flash_attn
# returns immediately without installing or building anything (e.g. Ascend
# where the kernels are CUDA-only and no NPU equivalent ships in the package).
PLATFORM_FLASH_ATTN_INSTALL=1
# Whether the platform has prebuilt flash-attn wheels available on the
# Dao-AILab GitHub releases. When 0, install_flash_attn skips the wheel and
# does a `uv pip install flash-attn==<ver> --no-build-isolation` source build.
# Only consulted when PLATFORM_FLASH_ATTN_INSTALL=1.
PLATFORM_FLASH_ATTN_PREBUILT=0
# User-level opt-out, set by --no-flash-attn. Wins over the platform default
# so the user can skip flash-attn on platforms where it would otherwise
# install (e.g. when build deps aren't available on the host).
DISABLE_FLASH_ATTN=0
# User-level opt-out for apex, set by --no-apex. Wins over the platform default.
DISABLE_APEX=0
# User-level opt-out for natten, set by --no-natten.
DISABLE_NATTEN=0
# Install the larger CUDA-enabled PaddlePaddle wheel for diffusion OCR rewards.
INSTALL_PADDLE_GPU=0
# Platform torchcodec pin; when set it wins over the version-derived one (the
# derived pin has no wheels on e.g. Ascend/aarch64). Set by configure_<platform>.
PLATFORM_TORCHCODEC_SPEC=""
# Whether apply_torch_override should rewrite the pyproject.toml `torchcodec`
# pin from ==0.2 to >=0.5. The ==0.2 line in override-dependencies has wheels
# only for x86_64 + torch 2.5/2.6, so it breaks on AMD (torch 2.8 from rocm
# index) and on Ascend (aarch64). Set per-platform by configure_<platform>.
PLATFORM_RELAX_TORCHCODEC=0
# Extra entries (full PEP 508 specifiers) inserted into the pyproject.toml
# `override-dependencies` array by apply_torch_override. Use this for
# platform-specific transitive pins that aren't in the original file
# (e.g. `"evdev<1.9"` on Ascend where newer evdev fails to build against
# older kernel headers). Set per-platform by configure_<platform>.
PLATFORM_EXTRA_OVERRIDES=()
# Override entries that replace the project-wide pin for the same package
# (that pin is removed first). apply_torch_override adds the ones a torch
# version needs.
ENV_OVERRIDE_REPLACEMENTS=()
# torchvision version an environment pairs with its torch when that index does
# not follow torchvision's usual numbering. Set by apply_env_torch_source.
ENV_TORCHVISION_VERSION=""
# Extra entries (full PEP 508 specifiers) inserted into the pyproject.toml
# `constraint-dependencies` array by apply_torch_override. Unlike
# PLATFORM_EXTRA_OVERRIDES, constraints intersect with constituent package
# bounds rather than replacing them. Set per-platform by configure_<platform>.
PLATFORM_EXTRA_CONSTRAINTS=()
# Package names inserted into the pyproject.toml `exclude-dependencies` array
# by apply_torch_override. Unlike PLATFORM_EXTRA_OVERRIDES (which only rewrites
# version constraints), these make the resolver ignore the package entirely.
# Use this for packages with no wheel for the target ABI, where an override
# can't help (e.g. tensorflow-addons has no cp312 wheel for any version).
PLATFORM_EXCLUDE_DEPS=()
# Markers for the pyproject.toml `environments` array, for torch wheels that
# cover only some of the Pythons and platforms `uv sync` resolves for. Set by
# configure_<platform>.
PLATFORM_UV_ENVIRONMENTS=()
# Extra flags appended to every `uv sync`. Set by configure_<platform>.
PLATFORM_UV_SYNC_ARGS=()
# Whether the venv exposes the interpreter's system site-packages.
PLATFORM_SYSTEM_SITE_PACKAGES=0
# Name of a function run after the venv is created and activated, before the
# first `uv sync`. Set by configure_<platform>; empty means no hook.
PLATFORM_VENV_HOOK=""
# Distributions a vendor image provides (torch and its device extension),
# whose metadata seed_vendor_torch_metadata copies into the venv. Set by
# configure_<platform>.
PLATFORM_VENDOR_DISTS=()
# ERE matching lines to drop from embodied/envs/common.txt, for platforms where
# some of those wheels are unusable. Set by configure_<platform>.
PLATFORM_COMMON_REQ_EXCLUDE_RE=""
# Default torch-backend per platform; user can override by exporting
# UV_TORCH_BACKEND before invoking this script.
DEFAULT_BACKEND_NVIDIA="auto"
# AMD composes UV_TORCH_BACKEND=rocm<version>; --rocm picks the version. When
# unset, configure_amd detects the system's ROCm version and auto-picks the
# minimum torch version on https://download.pytorch.org/whl/torch/ that has a
# matching +rocm<version> wheel. ROCm 10 and later use AMD_TORCH_INDEX instead.
AMD_TORCH_INDEX="https://stable.repo.amd.com/rocm/whl-next"
# The uv constraint file pinning a ROCm 10 install to AMD_TORCH_INDEX's torch
# builds. configure_amd creates it, install_amd_extras removes it.
AMD_TORCH_CONSTRAINT_FILE=""
# Add new platforms by extending SUPPORTED_PLATFORMS, defining
# configure_<platform> + install_<platform>_extras, and routing in their
# respective dispatchers below.
SUPPORTED_PLATFORMS=("nvidia" "amd" "ascend" "musa" "kunlun" "biren" "metax" "iluvatar")
TEST_BUILD=${TEST_BUILD:-0}
UNINSTALL_FA4=${UNINSTALL_FA4:-0}
# Set by select_flash_attn_variant: 1 when this venv keeps FA4 and skips FA2.
FA4_KEPT=0
# Absolute path to this script (resolves symlinks)
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
USE_MIRRORS=0
# GitHub proxy prefix for clones and release downloads. Read from the
# environment so a caller (e.g. the Docker build arg of the same name) can pick
# a proxy that is fast on its network. It only takes effect with --use-mirror,
# where it defaults to https://gh-proxy.com/ (see setup_mirror).
GITHUB_PREFIX="${GITHUB_PREFIX:-}"
NO_ROOT=0
# Install RLinf editable by default inside a full repository checkout so the
# `rlinf` CLI entry point is available in the venv. Docker builds only copy
# pyproject.toml and requirements/, so they automatically stay --no-install-project.
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
if [ -d "$REPO_ROOT/rlinf" ] && [ -f "$REPO_ROOT/README.md" ] && [ -f "$REPO_ROOT/LICENSE" ]; then
    NO_INSTALL_RLINF_CMD=""
else
    NO_INSTALL_RLINF_CMD="--no-install-project"
fi
SUPPORTED_TARGETS=("embodied" "agentic" "docs")
SUPPORTED_ENGINES=("sglang" "vllm" "phyai")
SUPPORTED_MODELS=("openvla" "openvla-oft" "openpi" "psi0" "pi0_fast" "gr00t" "gr00t_n1d6" "gr00t_n1d7" "dexbotic" "starvla" "lingbotvla" "lingbotvlav2" "dreamzero" "fastwam" "cosmos3" "openwam" "qwen3_vl" "abot_m0" "molmoact2" "evo1" "diffusion")
SUPPORTED_ENVS=("behavior" "maniskill_libero" "libero" "metaworld" "calvin" "isaaclab" "robocasa" "robocasa365" "franka" "franka-ros" "frankasim" "robotwin" "rmbench" "robodojo" "habitat" "opensora" "wan" "genesis" "geniesim" "xsquare_turtle2" "liberopro" "liberoplus" "roboverse" "embodichain" "d4rl" "mujoco_warp" "dosw1" "gim_arm" "so101" "lekiwi" "piper" "arx5" "ur5e" "yam" "dummy" "polaris" "supermimic" "simple" "robolab" "dexjoco")

#=======================Utility Functions=======================

print_help() {
        cat <<EOF
Usage: bash install.sh <target> [options]

Targets:
    embodied               Install embodied model and envs (default).
    agentic                Install agentic stack (Megatron etc.).
    docs                   Install documentation requirements.

Options (for target=embodied):
    --model <name>         Embodied model to install: ${SUPPORTED_MODELS[*]}.
    --env <name>           Single environment to install: ${SUPPORTED_ENVS[*]}.
    --paddle-gpu           Install CUDA-enabled PaddlePaddle for diffusion OCR rewards.

Common options:
    -h, --help             Show this help message and exit.
    --venv <dir>           Virtual environment directory name (default: .venv).
    --torch <version>      Override torch version (e.g., 2.7.0). torchvision/torchaudio are derived
                           automatically (torchvision=0.<minor+15>.<patch>, torchaudio=<torch>).
                           torchcodec is left untouched. Patches pyproject.toml in place for the
                           duration of the install; the original is restored on exit. On
                           --platform amd, defaults to the lowest torch version with a matching
                           +rocm<version> wheel on https://download.pytorch.org/whl/torch/,
                           unless the model or environment selects its own recipe.
    --engine <name>        Rollout engine: sglang or vllm for target=agentic (default: sglang),
                           or sglang / phyai for target=embodied (phyai requires
                           --model openpi --env libero; sglang supports standalone
                           --env libero|maniskill_libero or --model cosmos3).
                           One venv holds one engine -- they pin the
                           same kernel libraries to different versions, so run install.sh
                           twice with different --venv to get both.
    --sglang <version>     Override sglang version (e.g., 0.5.4). Must be one of the
                           versions in requirements/agentic/; torch is derived from it.
                           Applies to target agentic, embodied --engine sglang, and --model qwen3_vl.
    --vllm <version>       Override vllm version (e.g., 0.23.0). Must be one of the
                           versions in requirements/agentic/.
    --transformers <version> Override transformers version (e.g., 4.57.1). Patches
                           the == pinned version in agentic extras; restored on exit.
    --platform <name>      Hardware platform: nvidia (default, fully tested), amd (experimental,
                           ROCm), ascend (experimental, NPU), musa (experimental, Moore
                           Threads), kunlun (experimental, Kunlunxin), biren (experimental,
                           SUPA), metax (experimental, MetaX MACA), or iluvatar
                           (experimental, CoreX). Sets UV_TORCH_BACKEND where applicable
                           (auto / rocm<version> / cpu); export UV_TORCH_BACKEND yourself
                           to bypass (e.g. UV_TORCH_BACKEND=cu124). Ascend uses CPU torch
                           from PyPI and adds torch-npu in install_ascend_extras. MUSA,
                           Biren, MetaX, and Iluvatar install no torch: run inside the
                           corresponding vendor runtime and reuse its torch stack via a
                           --system-site-packages venv. KUNLUN clones the
                           training-suite image's complete torch environment into --venv using
                           /opt/clone-uv-env.sh, so torch/torch-kunlun and their dependencies
                           are reused.
    --rocm <version>       ROCm version for --platform amd. When unset, auto-detected from the
                           system (/opt/rocm/.info/version, hipconfig, rocminfo). Composes
                           UV_TORCH_BACKEND=rocm<version>; ROCm 10 and later install torch
                           from AMD's index instead. Ignored on other platforms.
    --python <version>     Python version for the venv (e.g. 3.11.14). Defaults to 3.11.14,
                           3.12 for arx5, or 3.12.12 for agentic on the mcore 0.18 stack
                           (torch 2.11 / 2.14). Must be >=3.10. Some envs (behavior, d4rl)
                           require 3.10 and will override this.
    --use-mirror           Use mirrors for faster downloads. GitHub downloads go through
                           the proxy in the GITHUB_PREFIX environment variable
                           (default https://gh-proxy.com/).
    --no-root              Avoid system dependency installation for non-root users. Only use this if you are certain system dependencies are already installed.
    --no-flash-attn        Skip flash-attn install. Useful when the host lacks a CUDA build
                           toolchain or when the platform has no flash-attn support
                           (Ascend/MUSA/Kunlun).
    --no-apex              Skip apex install. Useful when Megatron-LM is not needed and
                           CUDA toolchain mismatch prevents download apex of the right version.
    --no-natten            Skip natten install. Useful when no SHI-Labs wheel matches the
                           installed torch x cuda x python combo; install manually from
                           https://whl.natten.org instead.
    --install-rlinf        Install RLinf itself into the python (default in a repo checkout).
    --no-install-rlinf     Skip installing RLinf itself (--no-install-project).
EOF
}

parse_args() {
    if [ "$#" -eq 0 ]; then
        print_help
        exit 0
    fi

    while [ "$#" -gt 0 ]; do
        case "$1" in
            -h|--help)
                print_help
                exit 0
                ;;
            --venv)
                if [ -z "${2:-}" ]; then
                    echo "--venv requires a directory name argument." >&2
                    exit 1
                fi
                VENV_DIR="${2:-}"
                shift 2
                ;;
            --python)
                if [ -z "${2:-}" ]; then
                    echo "--python requires a version argument (e.g. 3.11.14)." >&2
                    exit 1
                fi
                PYTHON_VERSION="${2:-}"
                USER_SET_PYTHON=1
                shift 2
                ;;
            --torch)
                if [ -z "${2:-}" ]; then
                    echo "--torch requires a version argument (e.g. 2.7.0)." >&2
                    exit 1
                fi
                TORCH_VERSION="${2:-}"
                shift 2
                ;;
            --sglang)
                if [ -z "${2:-}" ]; then
                    echo "--sglang requires a version argument (e.g. 0.5.4)." >&2
                    exit 1
                fi
                SGLANG_VERSION="${2:-}"
                shift 2
                ;;
            --vllm)
                if [ -z "${2:-}" ]; then
                    echo "--vllm requires a version argument (e.g. 0.23.0)." >&2
                    exit 1
                fi
                VLLM_VERSION="${2:-}"
                shift 2
                ;;
            --engine)
                if [[ ! " ${SUPPORTED_ENGINES[*]} " =~ " ${2:-} " ]]; then
                    echo "--engine requires one of: ${SUPPORTED_ENGINES[*]}." >&2
                    exit 1
                fi
                ENGINE="${2:-}"
                shift 2
                ;;
            --transformers)
                if [ -z "${2:-}" ]; then
                    echo "--transformers requires a version argument (e.g. 4.57.1)." >&2
                    exit 1
                fi
                TRANSFORMERS_VERSION="${2:-}"
                shift 2
                ;;
            --platform)
                if [ -z "${2:-}" ]; then
                    echo "--platform requires one of: ${SUPPORTED_PLATFORMS[*]}." >&2
                    exit 1
                fi
                PLATFORM="${2:-}"
                shift 2
                ;;
            --rocm)
                if [ -z "${2:-}" ]; then
                    echo "--rocm requires a version argument (e.g. 6.3)." >&2
                    exit 1
                fi
                ROCM_VERSION="${2:-}"
                shift 2
                ;;
            --model)
                if [ -z "${2:-}" ]; then
                    echo "--model requires a model name argument." >&2
                    exit 1
                fi
                MODEL="${2:-}"
                shift 2
                ;;
            --env)
                if [ -n "$ENV_NAME" ]; then
                    echo "Only one --env can be specified." >&2
                    exit 1
                fi
                ENV_NAME="${2:-}"
                shift 2
                ;;
            --use-mirror)
                USE_MIRRORS=1
                shift
                ;;
            --paddle-gpu)
                INSTALL_PADDLE_GPU=1
                shift
                ;;
            --no-root)
                NO_ROOT=1
                shift
                ;;
            --install-rlinf)
                NO_INSTALL_RLINF_CMD=""
                shift
                ;;
            --no-install-rlinf)
                NO_INSTALL_RLINF_CMD="--no-install-project"
                shift
                ;;
            --no-flash-attn)
                DISABLE_FLASH_ATTN=1
                shift
                ;;
            --no-apex)
                DISABLE_APEX=1
                shift
                ;;
            --no-natten)
                DISABLE_NATTEN=1
                shift
                ;;
            --*)
                echo "Unknown option: $1" >&2
                echo "Use --help to see available options." >&2
                exit 1
                ;;
            *)
                if [ -z "$TARGET" ]; then
                    TARGET="$1"
                    shift
                else
                    echo "Unexpected positional argument: $1" >&2
                    echo "Use --help to see usage." >&2
                    exit 1
                fi
                ;;
        esac
    done

    if [ -z "$TARGET" ]; then
        TARGET="embodied"
    fi
}

validate_python_version() {
    # Reject malformed versions (must be X.Y or X.Y.Z with numeric components).
    if [[ ! "$PYTHON_VERSION" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
        echo "--python must be of form X.Y or X.Y.Z (got '$PYTHON_VERSION')." >&2
        exit 1
    fi

    # Soft-check against pyproject.toml's requires-python = ">=3.10".
    local py_major py_minor _py_patch
    IFS='.' read -r py_major py_minor _py_patch <<< "$PYTHON_VERSION"
    local mm="${py_major}.${py_minor}"
    if [ "$(printf '%s\n3.10\n' "$mm" | sort -V | head -n1)" != "3.10" ]; then
        echo "[install.sh] WARNING: Python ${PYTHON_VERSION} is below the pyproject.toml requires-python minimum (>=3.10). The install may fail." >&2
    fi
}

validate_engine() {
    [ -z "$ENGINE" ] && return 0

    if [ "$TARGET" = "embodied" ]; then
        case "$ENGINE" in
            phyai)
                if [ "$MODEL" != "openpi" ] || [ "$ENV_NAME" != "libero" ]; then
                    echo "--engine phyai currently requires --model openpi --env libero." >&2
                    exit 1
                fi
                if [ "$PLATFORM" != "nvidia" ]; then
                    echo "--engine phyai currently requires --platform nvidia." >&2
                    exit 1
                fi
                local py_major py_minor _py_patch
                IFS='.' read -r py_major py_minor _py_patch <<< "$PYTHON_VERSION"
                if [ "$py_major" -lt 3 ] || { [ "$py_major" -eq 3 ] && [ "$py_minor" -lt 12 ]; }; then
                    echo "--engine phyai requires Python >=3.12 (got ${PYTHON_VERSION})." >&2
                    exit 1
                fi
                ;;
            sglang)
                if [ -n "$MODEL" ] && [ "$MODEL" != "cosmos3" ]; then
                    echo "--engine sglang under target=embodied currently supports --model cosmos3 or no --model (got --model ${MODEL})." >&2
                    exit 1
                fi
                if [ -n "$SGLANG_VERSION" ] && [ "$SGLANG_VERSION" != "$EMBODIED_SGLANG_VERSION" ]; then
                    echo "--engine sglang under target=embodied pins SGLang ${EMBODIED_SGLANG_VERSION} (got --sglang ${SGLANG_VERSION})." >&2
                    exit 1
                fi
                case "$ENV_NAME" in
                    libero|maniskill_libero) ;;
                    *)
                        echo "--engine sglang under target=embodied currently requires --env libero or --env maniskill_libero (got '${ENV_NAME}')." >&2
                        exit 1
                        ;;
                esac
                ;;
            *)
                echo "target=embodied supports only --engine sglang or --engine phyai." >&2
                exit 1
                ;;
        esac
    elif [ "$TARGET" = "agentic" ]; then
        if [ "$ENGINE" = "phyai" ]; then
            echo "--engine phyai is supported only with target=embodied." >&2
            exit 1
        fi
    else
        echo "--engine is not supported when target=${TARGET}." >&2
        exit 1
    fi
}

# lerobot depends on opencv-python-headless, which writes the same cv2 package
# as the opencv-python that real-robot envs request, so whichever wheel lands
# last decides whether cv2 can open a camera window. Keep only the GUI wheel at
# the version lerobot resolved; --no-deps leaves that resolution untouched.
use_opencv_gui_wheel() {
    local ver
    ver=$(uv pip show opencv-python-headless 2>/dev/null | sed -n 's/^Version: //p') || true
    [ -n "$ver" ] || return 0
    uv pip uninstall opencv-python opencv-python-headless
    uv pip install --no-deps "opencv-python==${ver}"
}

# The GUI wheel above links libGL, which a robot computer that only captures
# frames does not need and may not have. Restore the headless build lerobot
# resolved, at the same version.
use_opencv_headless_wheel() {
    local ver
    ver=$(uv pip show opencv-python 2>/dev/null | sed -n 's/^Version: //p') || true
    [ -n "$ver" ] || return 0
    uv pip uninstall opencv-python opencv-python-headless
    uv pip install --no-deps "opencv-python-headless==${ver}"
}

#=======================PLATFORM CONFIG=======================
# Per-platform runtime env-var configuration. Each configure_<platform> runs
# before any uv operation, so set everything that affects how dependencies
# resolve here (UV_TORCH_BACKEND, indexes, build flags, etc.). All functions
# respect a pre-existing UV_TORCH_BACKEND from the caller's environment.

# Detect installed ROCm version. Prints major.minor on success, returns 1 on
# failure. Probes the standard locations in order of reliability.
detect_rocm_version() {
    local raw=""
    if [ -f /opt/rocm/.info/version ]; then
        raw=$(head -n1 /opt/rocm/.info/version 2>/dev/null)
    fi
    # ROCm 10 has no .info/version, and its hipconfig reports the HIP version
    # (7.17 on ROCm 10.2), so read rocm-core's header first.
    local version_h=/opt/rocm/include/rocm-core/rocm_version.h
    if [ -z "$raw" ] && [ -f "$version_h" ]; then
        raw=$(awk '/#define ROCM_VERSION_(MAJOR|MINOR)[[:space:]]/ {printf "%s%s", sep, $3; sep="."}' "$version_h")
    fi
    if [ -z "$raw" ] && command -v hipconfig &>/dev/null; then
        raw=$(hipconfig --version 2>/dev/null | head -n1)
    fi
    if [ -z "$raw" ] && command -v rocminfo &>/dev/null; then
        raw=$(rocminfo 2>/dev/null | grep -i 'ROCm Version' | head -n1)
    fi
    [ -z "$raw" ] && return 1

    local mm
    mm=$(echo "$raw" | grep -oE '[0-9]+\.[0-9]+' | head -n1)
    [ -z "$mm" ] && return 1
    echo "$mm"
}

# ISA of the first GPU the ROCm stack reports, e.g. gfx942. Prints it on
# success, returns 1 when no GPU is visible; gfx000 is the CPU agent.
detect_amd_gfx_arch() {
    local raw=""
    if command -v rocminfo &>/dev/null; then
        raw=$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]{3,}' | grep -v '^gfx000$' | head -n1)
    fi
    if [ -z "$raw" ] && command -v rocm_agent_enumerator &>/dev/null; then
        raw=$(rocm_agent_enumerator 2>/dev/null | grep -oE 'gfx[0-9a-f]{3,}' | grep -v '^gfx000$' | head -n1)
    fi
    [ -z "$raw" ] && return 1
    echo "$raw"
}

# Whether a gfx ISA is CDNA, the compute-only Instinct line. Those parts have no
# rasterization hardware, so Mesa's RADV cannot render on them.
amd_gfx_is_cdna() {
    case "$1" in
        gfx908|gfx90a|gfx940|gfx941|gfx942|gfx950) return 0 ;;
        *) return 1 ;;
    esac
}

# Whether flash-attn needs its Triton backend on these AMD targets. The ROCm
# flash-attn wheels install_flash_attn selects carry Composable Kernel code for
# gfx90a and gfx942 only; on any other ISA the default backend crashes on the
# first call. $1 is the detected ISA; without a visible GPU (a docker build)
# the targets come from PYTORCH_ROCM_ARCH. Unknown targets keep the default.
amd_flash_attn_needs_triton() {
    local archs="${1:-${PYTORCH_ROCM_ARCH:-}}" arch
    [ -n "$archs" ] || return 1
    for arch in ${archs//;/ }; do
        case "$arch" in
            gfx90a|gfx942) ;;
            *) return 0 ;;
        esac
    done
    return 1
}

# Whether ROCm $1 takes torch from AMD_TORCH_INDEX.
amd_rocm_uses_amd_index() {
    [ "${1%%.*}" -ge 10 ]
}

# The device-<gfx> extras for PYTORCH_ROCM_ARCH (set by docker builds, or to
# cover several GPU types), else the detected ISA ($1), else device-all.
amd_torch_device_extras() {
    local archs="${PYTORCH_ROCM_ARCH:-${1:-}}" arch extras=""
    for arch in ${archs//;/ }; do
        extras="${extras:+${extras},}device-${arch%%:*}"
    done
    echo "${extras:-device-all}"
}

# "<torchvision> <torchaudio>" that AMD_TORCH_INDEX pairs with torch $2 on
# ROCm $1 (X.Y.Z); they break the usual torchvision/torchaudio numbering.
amd_index_torch_companions() {
    case "$1:$2" in
        10.2.0:2.13.0) echo "0.28.0 2.11.0.2" ;;
        10.2.0:2.14.0) echo "0.29.0 2.11.0.3" ;;
        10.2.0:2.15.0) echo "0.29.2 2.11.1" ;;
        *) return 1 ;;
    esac
}

# Find a torch version on the PyTorch wheel index that has a +rocm<rocm_ver>
# Linux x86_64 wheel matching PYTHON_VERSION's cpXY tag. Prefers the smallest
# version >= 2.5; falls back to the highest available wheel if no >= 2.5 wheel
# exists. Uses the NJU mirror (per-ROCm subdir) when --use-mirror is set,
# otherwise the upstream universal index. Echoes X.Y.Z on success, returns 1
# on failure. ROCm 10 and later use AMD_TORCH_INDEX.
detect_torch_for_rocm() {
    local rocm_ver="$1"

    if ! command -v curl &>/dev/null; then
        echo "[install.sh] curl not found; cannot auto-detect torch version." >&2
        return 1
    fi

    local url
    if amd_rocm_uses_amd_index "$rocm_ver"; then
        url="${AMD_TORCH_INDEX}/torch/"
    elif [ "$USE_MIRRORS" -eq 1 ]; then
        url="https://mirrors.nju.edu.cn/pytorch/whl/rocm${rocm_ver}/torch/"
    else
        url="https://download.pytorch.org/whl/torch/"
    fi

    # Python ABI tag (e.g. 3.11.14 -> cp311). The venv hasn't been created yet
    # at this point, so derive it from the PYTHON_VERSION script global.
    local py_major py_minor _py_patch
    IFS='.' read -r py_major py_minor _py_patch <<< "$PYTHON_VERSION"
    local py_tag="cp${py_major}${py_minor}"

    local html
    html=$(curl -fsSL --max-time 30 "$url" 2>/dev/null) || {
        echo "[install.sh] Failed to fetch ${url}." >&2
        return 1
    }

    # Wheel filenames look like:
    #   torch-2.8.0+rocm6.4-cp311-cp311-manylinux_2_28_x86_64.whl
    # The abi tag may have a trailing 't' (free-threaded build); the platform
    # tag covers manylinux_*_x86_64 / manylinux<digits>_x86_64 / linux_x86_64
    # (NJU and upstream both stick to manylinux_2_28 for recent ROCm wheels,
    # but allow the older tags for forward-compat).
    local rocm_re="${rocm_ver//./\\.}"
    local versions
    versions=$(echo "$html" \
        | grep -oE "torch-[0-9]+\.[0-9]+\.[0-9]+\+rocm${rocm_re}(\.[0-9]+)?-${py_tag}-${py_tag}t?-(manylinux[^-]*|linux)_x86_64\.whl" \
        | sed -E 's/torch-([0-9]+\.[0-9]+\.[0-9]+).*/\1/' \
        | sort -uV)
    [ -z "$versions" ] && return 1

    # Prefer the smallest version >= 2.5.0; otherwise take the highest
    # available wheel (which the project may still reject at install time, but
    # surfaces a usable starting point).
    local picked=""
    while IFS= read -r v; do
        if [ "$(printf '%s\n2.5.0\n' "$v" | sort -V | head -n1)" = "2.5.0" ]; then
            picked="$v"
            break
        fi
    done <<< "$versions"
    if [ -z "$picked" ]; then
        picked=$(echo "$versions" | tail -n1)
    fi
    echo "$picked"
}

# Prints "MAJOR MINOR" (e.g. "12 4") on success, returns 1 if no CUDA is
# available. Probes torch.version.cuda first (safe None check), then falls
# back to nvcc so callers work both before and after the venv is populated.
detect_cuda_major_minor() {
    local mm
    if mm=$(python - <<'EOF' 2>/dev/null
import torch, sys
v = torch.version.cuda
if v is None:
    sys.exit(1)
parts = v.split(".")
print(parts[0], parts[1] if len(parts) > 1 else "0")
EOF
    ); then
        echo "$mm"
        return 0
    fi

    local nvcc_exe=""
    if command -v nvcc &>/dev/null; then
        nvcc_exe=$(command -v nvcc)
    elif [ -x /usr/local/cuda/bin/nvcc ]; then
        nvcc_exe="/usr/local/cuda/bin/nvcc"
    fi
    [ -z "$nvcc_exe" ] && return 1
    local ver
    ver=$("$nvcc_exe" --version | grep 'Cuda compilation tools' | awk '{print $5}' | tr -d ',')
    [ -z "$ver" ] && return 1
    echo "${ver%%.*} ${ver#*.}"
}

# Export TORCH_CUDA_ARCH_LIST for extensions built from source. CUDA 12.8+
# adds Blackwell (sm_100); earlier toolkits reject that target.
set_torch_cuda_arch_list() {
    local cuda_mm cuda_major cuda_minor
    cuda_mm=$(detect_cuda_major_minor) || {
        echo "Could not detect the CUDA version; cannot build CUDA extensions." >&2
        exit 1
    }
    cuda_major="${cuda_mm%% *}"
    cuda_minor="${cuda_mm##* }"
    if [ "$cuda_major" -gt 12 ] || { [ "$cuda_major" -eq 12 ] && [ "$cuda_minor" -ge 8 ]; }; then
        export TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0;10.0"
    else
        export TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0"
    fi
}

detect_nvidia_driver_max_cuda() {
    command -v nvidia-smi &>/dev/null || return 1
    local ver maj min
    ver=$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -1 | grep -oE '[0-9]+\.[0-9]+')
    [ -n "$ver" ] || return 1
    maj=${ver%%.*}
    min=${ver#*.}
    echo "$(( maj * 10 + min ))"
}

# Prints the newest cuXXX tag <= driver_num that publishes the given torch
# version. Returns 1 when no index has the wheel, and 2 when an index cannot be
# fetched, so a network failure never silently selects an older CUDA build.
detect_nvidia_torch_cuda_tag() {
    local torch_ver="$1" index_base="$2" driver_num="$3"
    local ver_re n url listing http_code attempt
    local listing_file
    ver_re=$(printf '%s' "$torch_ver" | sed 's/\./\\./g')
    listing_file=$(mktemp)
    for n in 130 129 128 126 124 121 118; do
        [ "$n" -le "$driver_num" ] || continue
        url="${index_base}/cu${n}/torch/"
        http_code=""
        # curl on Ubuntu 20.04 lacks --retry-all-errors, so retry explicitly.
        for attempt in 1 2 3 4; do
            http_code=$(curl -sSL --max-time 60 -o "$listing_file" -w '%{http_code}' "$url" 2>/dev/null) || http_code="000"
            case "$http_code" in
                200|403|404) break ;;
            esac
            echo "[install.sh] Fetching ${url} failed (HTTP ${http_code}, attempt ${attempt}/4)." >&2
            [ "$attempt" -lt 4 ] && sleep $(( attempt * 5 ))
        done
        case "$http_code" in
            200) ;;
            403|404) continue ;;
            *)
                echo "[install.sh] ERROR: could not fetch ${url}; refusing to fall back to an older CUDA build." >&2
                rm -f "$listing_file"
                return 2
                ;;
        esac
        listing=$(cat "$listing_file")
        if grep -qE "torch-${ver_re}(%2B|\+)cu${n}-" <<< "$listing"; then
            rm -f "$listing_file"
            echo "cu${n}"
            return 0
        fi
    done
    rm -f "$listing_file"
    return 1
}

configure_nvidia() {
    PLATFORM_TORCH_STR=""
    PLATFORM_TORCH_INDEX=""
    PLATFORM_TORCH_PACKAGES=()
    PLATFORM_VENV_EXPORTS=(
        "export NVIDIA_DRIVER_CAPABILITIES=all"
        "export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json"
        "export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json"
    )
    PLATFORM_FLASH_ATTN_INSTALL=1
    PLATFORM_FLASH_ATTN_PREBUILT=1
    PLATFORM_RELAX_TORCHCODEC=0
    PLATFORM_TORCHCODEC_SPEC=""
    PLATFORM_EXTRA_OVERRIDES=()
    PLATFORM_UV_SYNC_ARGS=()
    PLATFORM_SYSTEM_SITE_PACKAGES=0
    PLATFORM_VENV_HOOK=""
    PLATFORM_COMMON_REQ_EXCLUDE_RE=""
    PLATFORM_CUDA_TAG=""
    local _uvtb_user_set=1
    if [ -z "${UV_TORCH_BACKEND:-}" ]; then
        _uvtb_user_set=0
        export UV_TORCH_BACKEND="$DEFAULT_BACKEND_NVIDIA"
    fi

    local _torch_ver _tmaj _tmin _rest _driver_num _index_base _cuda_tag
    _torch_ver="$TORCH_VERSION"
    if [ -z "$_torch_ver" ] && [ -f "$PYPROJECT_FILE" ]; then
        _torch_ver=$(sed -nE 's/.*"torch==([^"+]+).*".*/\1/p' "$PYPROJECT_FILE" | head -1)
    fi
    _tmaj=${_torch_ver%%.*}
    _rest=${_torch_ver#*.}
    _tmin=${_rest%%.*}
    if [ -n "$_torch_ver" ] && [[ "$_tmaj" =~ ^[0-9]+$ ]] && [[ "$_tmin" =~ ^[0-9]+$ ]] \
        && { [ "$_tmaj" -gt 2 ] || { [ "$_tmaj" -eq 2 ] && [ "$_tmin" -ge 11 ]; }; }; then
        local _cpu_only=0
        # An explicit UV_TORCH_BACKEND=cuXXX wins over driver detection, for
        # hosts with CUDA forward-compatibility libraries installed.
        if [ "$_uvtb_user_set" -eq 1 ] && [[ "$UV_TORCH_BACKEND" =~ ^cu[0-9]+$ ]]; then
            _driver_num="${UV_TORCH_BACKEND#cu}"
            echo "[install.sh] UV_TORCH_BACKEND=${UV_TORCH_BACKEND} was set explicitly; using it instead of the detected driver CUDA version."
        elif ! _driver_num=$(detect_nvidia_driver_max_cuda); then
            local _cmm _cmaj _cmin
            if _cmm=$(detect_cuda_major_minor); then
                read -r _cmaj _cmin <<< "$_cmm"
                _driver_num=$(( _cmaj * 10 + _cmin ))
                echo "[install.sh] No NVIDIA driver detected; using CUDA toolkit ${_cmaj}.${_cmin} (cu${_driver_num}) for the torch build (e.g. docker build)."
            else
                _cpu_only=1
                echo "[install.sh] No NVIDIA driver or CUDA toolkit detected; using CPU-only torch."
            fi
        fi
        if [ "$USE_MIRRORS" -eq 1 ]; then
            _index_base="https://mirrors.tencent.com/pytorch-wheels/whl"
        else
            _index_base="https://download.pytorch.org/whl"
        fi
        local _tag_rc=1
        if [ "$_cpu_only" -eq 0 ]; then
            _tag_rc=0
            _cuda_tag=$(detect_nvidia_torch_cuda_tag "$_torch_ver" "$_index_base" "$_driver_num") || _tag_rc=$?
            if [ "$_tag_rc" -eq 2 ]; then
                exit 1
            fi
        fi
        if [ "$_cpu_only" -eq 1 ]; then
            PLATFORM_TORCH_STR=""
            PLATFORM_TORCH_INDEX="${_index_base}/cpu"
            PLATFORM_TORCH_PACKAGES=("torch" "torchvision" "torchaudio")
            if [ "$_uvtb_user_set" -eq 0 ]; then
                export UV_TORCH_BACKEND="cpu"
            fi
            echo "[install.sh] Routing torch ${_torch_ver} (cpu) through ${PLATFORM_TORCH_INDEX} (UV_TORCH_BACKEND=${UV_TORCH_BACKEND})."
        elif [ "$_tag_rc" -eq 0 ]; then
            PLATFORM_CUDA_TAG="$_cuda_tag"
            PLATFORM_TORCH_STR="+${_cuda_tag}"
            PLATFORM_TORCH_INDEX="${_index_base}/${_cuda_tag}"
            PLATFORM_TORCH_PACKAGES=("torch" "torchvision" "torchaudio")
            # PyPI's torchcodec links PyPI torch's CUDA (13 for torch 2.13).
            if [ "$_tmaj" -gt 2 ] || [ "$_tmin" -ge 12 ]; then
                PLATFORM_TORCH_PACKAGES+=("torchcodec")
            fi
            if [ "$_uvtb_user_set" -eq 0 ]; then
                export UV_TORCH_BACKEND="$_cuda_tag"
            fi
            echo "[install.sh] Driver supports CUDA <= ${_driver_num}; routing torch ${_torch_ver} (${_cuda_tag}) through ${PLATFORM_TORCH_INDEX} (UV_TORCH_BACKEND=${UV_TORCH_BACKEND})."
        else
            echo "[install.sh] Could not resolve a driver-compatible CUDA wheel for torch ${_torch_ver}; leaving torch on the default index (UV_TORCH_BACKEND=${UV_TORCH_BACKEND})." >&2
        fi
    fi
}

configure_amd() {
    if [ -z "$ROCM_VERSION" ]; then
        ROCM_VERSION=$(detect_rocm_version) || {
            echo "[install.sh] Could not auto-detect ROCm version; pass --rocm explicitly." >&2
            exit 1
        }
        echo "[install.sh] Auto-detected ROCm version: ${ROCM_VERSION}"
    fi

    if [[ ! "$ROCM_VERSION" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
        echo "--rocm must be of form X.Y or X.Y.Z (got '$ROCM_VERSION')." >&2
        exit 1
    fi

    if [ -z "$TORCH_VERSION" ]; then
        TORCH_VERSION=$(detect_torch_for_rocm "$ROCM_VERSION") || {
            echo "[install.sh] No compatible torch wheels found for ROCm ${ROCM_VERSION} (Python ${PYTHON_VERSION}). Pass --torch explicitly." >&2
            exit 1
        }
        echo "[install.sh] Auto-selected torch version for ROCm ${ROCM_VERSION}: ${TORCH_VERSION}"
    fi

    local gfx_arch
    gfx_arch=$(detect_amd_gfx_arch) || gfx_arch=""
    if amd_rocm_uses_amd_index "$ROCM_VERSION"; then
        # +rocmX.Y.Z wheels; triton and the ROCm runtime come from this index.
        local rocm_tag="$ROCM_VERSION"
        if [[ "$rocm_tag" =~ ^[0-9]+\.[0-9]+$ ]]; then
            rocm_tag="${rocm_tag}.0"
        fi
        PLATFORM_TORCH_STR="+rocm${rocm_tag}"
        PLATFORM_TORCH_INDEX="${AMD_TORCH_INDEX}/"
        PLATFORM_TORCH_PACKAGES=("torch" "torchvision" "torchaudio" "triton" "rocm" "rocm-bootstrap" "rocm-sdk-core" "rocm-sdk-libraries")
        # The ROCm 10.2 wheels exist for Linux x86_64 and Python >= 3.11 only.
        PLATFORM_UV_ENVIRONMENTS=("sys_platform == 'linux' and platform_machine == 'x86_64' and python_full_version >= '3.11'")
        if ! read -r PLATFORM_TORCHVISION_VERSION PLATFORM_TORCHAUDIO_VERSION \
            < <(amd_index_torch_companions "$rocm_tag" "$TORCH_VERSION"); then
            echo "[install.sh] WARNING: no known torchvision/torchaudio pairing for torch ${TORCH_VERSION} on ROCm ${rocm_tag}; using the usual numbering." >&2
        fi
        # uv has no ROCm 10 torch backend, so pin later `uv pip install`
        # calls to these builds. install_amd_extras removes the file.
        AMD_TORCH_CONSTRAINT_FILE=$(mktemp "${TMPDIR:-/tmp}/rlinf-torch-constraint.XXXXXX")
        echo "torch==${TORCH_VERSION}${PLATFORM_TORCH_STR}" > "$AMD_TORCH_CONSTRAINT_FILE"
        if [ -n "$PLATFORM_TORCHVISION_VERSION" ]; then
            echo "torchvision==${PLATFORM_TORCHVISION_VERSION}${PLATFORM_TORCH_STR}" >> "$AMD_TORCH_CONSTRAINT_FILE"
            echo "torchaudio==${PLATFORM_TORCHAUDIO_VERSION}${PLATFORM_TORCH_STR}" >> "$AMD_TORCH_CONSTRAINT_FILE"
        fi
        export UV_CONSTRAINT="${UV_CONSTRAINT:+${UV_CONSTRAINT} }${AMD_TORCH_CONSTRAINT_FILE}"
        echo "[install.sh] ROCm ${rocm_tag}: torch ${TORCH_VERSION}[$(amd_torch_device_extras "$gfx_arch")] from ${AMD_TORCH_INDEX}."
    else
        PLATFORM_TORCH_STR="+rocm${ROCM_VERSION}"
        if [ "$USE_MIRRORS" -eq 1 ]; then
            PLATFORM_TORCH_INDEX="https://mirrors.nju.edu.cn/pytorch/whl/rocm${ROCM_VERSION}"
        else
            PLATFORM_TORCH_INDEX="https://download.pytorch.org/whl/rocm${ROCM_VERSION}"
        fi
        # All four packages are routed through the ROCm index (and only that
        # index — see explicit=true on [[tool.uv.index]]). torchvision/torchaudio
        # arrive transitively via vllm/etc.; pytorch-triton-rocm arrives
        # transitively via torch. apply_torch_override promotes them to direct
        # deps in [project.dependencies] so [tool.uv.sources] mappings actually
        # take effect (uv only applies sources to direct deps).
        PLATFORM_TORCH_PACKAGES=("torch" "torchvision" "torchaudio" "pytorch-triton-rocm" "triton-rocm")
        if [ -z "${UV_TORCH_BACKEND:-}" ]; then
            export UV_TORCH_BACKEND="rocm${ROCM_VERSION}"
        fi
    fi
    # The Vulkan driver follows the GPU ISA, not the platform. RADV renders on
    # RDNA; on CDNA it reports the card as a usable discrete GPU and then fails
    # when SAPIEN allocates a render image, so those hosts render on Mesa's
    # software rasterizer. VK_DRIVER_FILES wins over VK_ICD_FILENAMES and
    # AMD_VULKAN_ICD steers Mesa back to RADV, so all three move together.
    # Undetected GPUs keep the RADV defaults.
    if [ -n "$gfx_arch" ] && amd_gfx_is_cdna "$gfx_arch"; then
        echo "[install.sh] Detected CDNA (${gfx_arch}); rendering with Mesa lavapipe."
        PLATFORM_VENV_EXPORTS=(
            "unset AMD_VULKAN_ICD"
            "export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
            "export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
        )
    else
        PLATFORM_VENV_EXPORTS=(
            "export AMD_VULKAN_ICD=RADV"
            "export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"
            "export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"
        )
    fi
    # flash-attn selects its backend at import time from this variable. A
    # source build reads it too and then skips the Composable Kernel code.
    if amd_flash_attn_needs_triton "$gfx_arch"; then
        echo "[install.sh] flash-attn will use its Triton backend on ${gfx_arch:-${PYTORCH_ROCM_ARCH}}."
        PLATFORM_VENV_EXPORTS+=("export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE")
        export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
    fi
    PLATFORM_FLASH_ATTN_INSTALL=1
    PLATFORM_FLASH_ATTN_PREBUILT=1
    PLATFORM_RELAX_TORCHCODEC=1
    PLATFORM_TORCHCODEC_SPEC=""
    PLATFORM_EXTRA_OVERRIDES=()
    PLATFORM_UV_SYNC_ARGS=()
    PLATFORM_SYSTEM_SITE_PACKAGES=0
    PLATFORM_VENV_HOOK=""
    PLATFORM_COMMON_REQ_EXCLUDE_RE=""
}

configure_ascend() {
    # Ascend NPU uses CPU torch from PyPI plus torch-npu installed via
    # install_ascend_extras. No platform-specific wheel index is needed
    # because there's no ascend-tagged torch on PyTorch's index — torch-npu
    # is the standalone package that adds the NPU backend at runtime.
    PLATFORM_TORCH_STR=""
    PLATFORM_TORCH_INDEX=""
    PLATFORM_TORCH_PACKAGES=()
    PLATFORM_VENV_EXPORTS=()
    # flash-attn is CUDA-only; skip the install entirely on Ascend instead
    # of trying (and failing) to build it from source.
    PLATFORM_FLASH_ATTN_INSTALL=0
    PLATFORM_FLASH_ATTN_PREBUILT=0
    PLATFORM_RELAX_TORCHCODEC=1
    # The derived pin (==0.2 for torch 2.6) is x86_64-only; Ascend is aarch64.
    # Keep a loose pin so uv can *resolve* torchcodec (embodied extra lists it),
    # but do not install the wheel — see PLATFORM_UV_SYNC_ARGS below.
    PLATFORM_TORCHCODEC_SPEC="torchcodec>=0.5"
    PLATFORM_EXTRA_OVERRIDES=()
    # PyPI torchcodec>=0.11 ships CUDA wheels by default (0.16.0 dlopens
    # libnvrtc.so.13). Ascend is CPU torch + torch-npu, so that import raises
    # OSError. GR00T n1.5 only catches ImportError/RuntimeError around
    # `import torchcodec`, which aborts libero_spatial_ppo_gr00t. Skip the
    # package; n1.5 uses decord (built from source on aarch64) instead.
    PLATFORM_UV_SYNC_ARGS=("--no-install-package" "torchcodec")
    PLATFORM_SYSTEM_SITE_PACKAGES=0
    PLATFORM_VENV_HOOK=""
    PLATFORM_COMMON_REQ_EXCLUDE_RE=""
    # torch-npu tracks torch 1:1 and needs a matching CANN (2.11.0 wants CANN
    # 8.5.0), so Ascend stays on torch 2.6. Bump with the hosts' CANN.
    if [ -z "$TORCH_VERSION" ]; then
        TORCH_VERSION="2.6.0"
        echo "[install.sh] ascend: pinning torch ${TORCH_VERSION} to match torch-npu/CANN (pass --torch to override)."
    fi
    if [ -z "${UV_TORCH_BACKEND:-}" ]; then
        # `cpu` keeps `uv pip install torch ...` calls fetching the CPU build
        # from download.pytorch.org/whl/cpu instead of PyPI's CUDA wheel.
        export UV_TORCH_BACKEND="cpu"
    fi
    # evdev's generated ecodes.c references KEY_* constants without including
    # <linux/input-event-codes.h>. On systems where userspace kernel headers
    # split input-event-codes.h out of input.h, the build fails with
    # "KEY_ALL_APPLICATIONS undeclared" etc. Force-include the header for all
    # C compilations during this install so the constants are always visible.
    if [ -f /usr/include/linux/input-event-codes.h ]; then
        export CFLAGS="${CFLAGS:+$CFLAGS }-include /usr/include/linux/input-event-codes.h"
    fi
}

# MUSA and Biren ship torch with its device extension (torch-musa, torch_supa)
# preinstalled in the vendor image, and neither extension is on PyPI. So these
# platforms install no torch of their own and instead reuse the image's
# interpreter and site-packages. The caller lists the image's distributions in
# PLATFORM_VENDOR_DISTS.
#
# Args:
#   $1: platform name, used in messages.
#   $2: hint printed when the image interpreter has no torch.
configure_vendor_torch_platform() {
    local platform="$1" missing_torch_hint="$2"
    if [ "$USER_SET_PYTHON" -eq 0 ]; then
        PYTHON_VERSION=$(python - <<'EOF'
import sys

print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
EOF
)
        echo "[install.sh] ${platform}: reusing the image interpreter, python ${PYTHON_VERSION}"
        validate_python_version
    fi
    # uv would otherwise pick a managed interpreter, which has no vendor torch.
    export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-system}"
    # Pin torch to the image's version so the seeded metadata satisfies it.
    if [ -z "$TORCH_VERSION" ]; then
        # Not `import torch`: that needs a device, which a build has not got.
        local _torch_probe
        _torch_probe=$(python - <<'EOF' 2>&1 || true
import importlib.metadata as metadata

print(metadata.version("torch").split("+")[0])
EOF
)
        if [[ "$_torch_probe" =~ ^[0-9]+\.[0-9]+ ]]; then
            TORCH_VERSION="$_torch_probe"
            echo "[install.sh] ${platform}: pinning torch ${TORCH_VERSION} to match the image."
        else
            echo "[install.sh] ${platform}: no torch found for the image interpreter ($(command -v python)); ${missing_torch_hint}" >&2
            echo "[install.sh] ${_torch_probe}" >&2
            exit 1
        fi
    fi
    PLATFORM_TORCH_STR=""
    # torch is resolved but never installed; the CPU index keeps the
    # multi-GB nvidia-* CUDA wheels out of the resolution.
    if [ "$USE_MIRRORS" -eq 1 ]; then
        PLATFORM_TORCH_INDEX="https://mirrors.tencent.com/pytorch-wheels/whl/cpu"
    else
        PLATFORM_TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    fi
    PLATFORM_TORCH_PACKAGES=("torch" "torchvision" "torchaudio")
    if [ -z "${UV_TORCH_BACKEND:-}" ]; then
        export UV_TORCH_BACKEND="cpu"
    fi
    # The device-visibility variables come from the platform's accelerator
    # manager, the vendor libraries are already on the image's LD_LIBRARY_PATH,
    # and the renderer is selected per run by the e2e/example scripts.
    PLATFORM_VENV_EXPORTS=()
    # The image ships the vendor's flash-attn builds, so there is nothing to
    # install; the CUDA sources would not build here anyway.
    PLATFORM_FLASH_ATTN_INSTALL=0
    PLATFORM_FLASH_ATTN_PREBUILT=0
    PLATFORM_RELAX_TORCHCODEC=1
    PLATFORM_TORCHCODEC_SPEC=""
    # The vendor torch builds are compiled against numpy 1.x. Overriding numpy
    # hides ml-dtypes>=0.6's numpy>=2 requirement (0.7+ links the NumPy 2.0
    # C-API), while overriding ml-dtypes would replace TensorFlow 2.15's ~=0.2.0.
    PLATFORM_EXTRA_OVERRIDES=("numpy<2")
    PLATFORM_EXTRA_CONSTRAINTS=("ml-dtypes<0.6")
    # Either vendor builds that only exist in the image, or CUDA-only kernels:
    # resolve them, never write them into the venv.
    PLATFORM_UV_SYNC_ARGS=("--inexact")
    local pkg
    for pkg in torch torchvision torchaudio torchcodec triton flash-attn \
        deepspeed vllm sglang xgrammar liger-kernel transformer-engine \
        torch-memory-saver; do
        PLATFORM_UV_SYNC_ARGS+=("--no-install-package" "$pkg")
    done
    PLATFORM_SYSTEM_SITE_PACKAGES=1
    PLATFORM_VENV_HOOK=seed_vendor_torch_metadata
    # The nvidia-* wheels pull a CUDA torch in behind them.
    PLATFORM_COMMON_REQ_EXCLUDE_RE='^[[:space:]]*nvidia-'
}

# uv does not see packages inherited through --system-site-packages, so any
# `uv pip install` needing torch or flash-attn would pull one in and shadow the
# image's vendor build. Copy the metadata of PLATFORM_VENDOR_DISTS (never the
# files) so uv treats them as installed. RECORD is left empty so an uninstall
# cannot delete the originals.
seed_vendor_torch_metadata() {
    VENV_DIR="$VENV_DIR" PLATFORM="$PLATFORM" VENDOR_DISTS="${PLATFORM_VENDOR_DISTS[*]}" python - <<'EOF'
import importlib.metadata as metadata
import os
import pathlib
import shutil
import subprocess
import sys

venv_python = pathlib.Path(os.environ["VENV_DIR"]) / "bin" / "python"
venv_site = pathlib.Path(
    subprocess.run(
        [str(venv_python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
)

KEEP = ("METADATA", "WHEEL", "INSTALLER", "top_level.txt", "entry_points.txt")

for name in os.environ["VENDOR_DISTS"].split():
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        continue
    # locate_file("") is the site-packages dir holding the distribution; the
    # dist-info spelling varies (torch-musa vs torch_musa), so glob for it.
    root = pathlib.Path(dist.locate_file(""))
    matches = [
        d
        for variant in {name, name.replace("_", "-"), name.replace("-", "_")}
        for d in root.glob(f"{variant}-{dist.version}.dist-info")
        if d.is_dir()
    ]
    if not matches:
        continue
    src = matches[0]
    if src.parent == venv_site:
        continue  # already the venv's own copy
    dst = venv_site / src.name
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for meta in KEEP:
        if (src / meta).is_file():
            shutil.copy2(src / meta, dst / meta)
    (dst / "RECORD").write_text("")
    print(
        f"[install.sh] {os.environ['PLATFORM']}: reusing the image's {name}=={dist.version}",
        file=sys.stderr,
    )
EOF
}

configure_musa() {
    configure_vendor_torch_platform musa "is this a Moore Threads training-suite container?"
    PLATFORM_VENDOR_DISTS=(torch torch_musa torchvision torchaudio flash_attn)
    # Ray also comes from the image.
    PLATFORM_UV_SYNC_ARGS+=("--no-install-package" "ray")
    # The MUSA image ships Python 3.10 and torchao 0.9.0; peft 0.19-0.21 raises
    # ImportError on any LoRA injection when torchao < 0.16 (huggingface/peft#3964),
    # and peft 0.22+ requires Python 3.11.
    PLATFORM_EXTRA_CONSTRAINTS+=("peft<0.19")
}

configure_biren() {
    configure_vendor_torch_platform biren "is this a SUPA runtime image?"
    PLATFORM_VENDOR_DISTS=(
        torch torch_supa torch_supa_ext torchvision torchaudio
        flashattn_train flashattn_infer triton
    )
}

configure_kunlun() {
    # Kunlun's Torch/XPU runtime is supplied by the base image. Clone that
    # complete uv environment into the requested --venv instead of forcing all
    # installs into the vendor's fixed environment path.
    local clone_script="${KUNLUN_CLONE_UV_ENV_SCRIPT:-/opt/clone-uv-env.sh}"
    if [ ! -f "$clone_script" ]; then
        echo "[install.sh] kunlun: environment clone script not found at '$clone_script'." >&2
        exit 1
    fi
    if [ ! -f "$VENV_DIR/bin/activate" ] || [ ! -x "$VENV_DIR/bin/python" ]; then
        echo "[install.sh] kunlun: cloning the base environment into '$VENV_DIR'."
        bash "$clone_script" "$VENV_DIR"
    else
        echo "[install.sh] kunlun: reusing existing environment at '$VENV_DIR'."
    fi

    local base_python="$VENV_DIR/bin/python"
    if [ ! -x "$base_python" ] || [ ! -f "$VENV_DIR/bin/activate" ]; then
        echo "[install.sh] kunlun: cloned environment at '$VENV_DIR' is missing python/activate." >&2
        exit 1
    fi

    local image_python_mm image_torch image_torch_public
    image_python_mm=$("$base_python" - <<'EOF'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
EOF
)
    if [ "$USER_SET_PYTHON" -eq 1 ] && [[ "$PYTHON_VERSION" != "${image_python_mm}"* ]]; then
        echo "[install.sh] kunlun: --python ${PYTHON_VERSION} does not match the cloned environment's Python ${image_python_mm}." >&2
        exit 1
    fi
    PYTHON_VERSION="$image_python_mm"

    image_torch=$("$base_python" - <<'EOF'
import importlib.metadata as metadata
try:
    print(metadata.version("torch"))
except metadata.PackageNotFoundError:
    pass
EOF
)
    if [ -z "$image_torch" ]; then
        echo "[install.sh] kunlun: torch is missing from '$VENV_DIR'." >&2
        exit 1
    fi
    image_torch_public="${image_torch%%+*}"
    if [ -n "$TORCH_VERSION" ] && [ "$TORCH_VERSION" != "$image_torch_public" ]; then
        echo "[install.sh] kunlun: --torch ${TORCH_VERSION} conflicts with the cloned environment's torch ${image_torch}." >&2
        echo "[install.sh] Do not replace the vendor Torch; clone an image with the required version instead." >&2
        exit 1
    fi
    TORCH_VERSION="$image_torch_public"

    PLATFORM_TORCH_STR=""
    PLATFORM_TORCH_INDEX=""
    PLATFORM_TORCH_PACKAGES=()
    PLATFORM_VENV_EXPORTS=()
    PLATFORM_FLASH_ATTN_INSTALL=0
    PLATFORM_FLASH_ATTN_PREBUILT=0
    PLATFORM_RELAX_TORCHCODEC=1
    local torch_major torch_rest torch_minor
    torch_major="${TORCH_VERSION%%.*}"
    torch_rest="${TORCH_VERSION#*.}"
    torch_minor="${torch_rest%%.*}"
    PLATFORM_TORCHCODEC_SPEC="$(derive_torchcodec_spec "$torch_major" "$torch_minor" 2>/dev/null || true)"
    [ -n "$PLATFORM_TORCHCODEC_SPEC" ] || PLATFORM_TORCHCODEC_SPEC="torchcodec>=0.8,<0.10"
    PLATFORM_EXTRA_OVERRIDES=()
    PLATFORM_UV_SYNC_ARGS=("--inexact")

    # These packages either replace the vendor torch or contain CUDA-specific
    # kernels. They may still be resolved as project dependencies, but uv must
    # leave any image-provided copy untouched.
    local pkg
    for pkg in torch torchvision torchaudio torchcodec triton flash-attn \
        xformers apex transformer-engine transformer-engine-torch \
        flashinfer-cubin flashinfer-python sglang-kernel vllm sglang xgrammar; do
        PLATFORM_UV_SYNC_ARGS+=("--no-install-package" "$pkg")
    done

    PLATFORM_SYSTEM_SITE_PACKAGES=0
    PLATFORM_VENV_HOOK=""
    PLATFORM_COMMON_REQ_EXCLUDE_RE=""

    if [ -n "${UV_TORCH_BACKEND:-}" ]; then
        echo "[install.sh] kunlun: ignoring UV_TORCH_BACKEND=${UV_TORCH_BACKEND}; using the cloned environment's vendor torch." >&2
        unset UV_TORCH_BACKEND
    fi
    echo "[install.sh] kunlun: using ${VENV_DIR} (python=${PYTHON_VERSION}, torch=${image_torch})."
}

configure_iluvatar() {
    # CoreX PyTorch is CUDA-API-compatible and already installed for the
    # vendor Python. Keep that wheel.
    configure_vendor_torch_platform iluvatar \
        "install the vendor CoreX PyTorch for this Python before install.sh."
    PLATFORM_VENDOR_DISTS=(torch torchvision torchaudio flash_attn triton)
}

configure_metax() {
    # The CUDA-compatible MACA build of torch ships preinstalled in the
    # MetaX MACA base image; it drives MACA devices through the standard
    # torch.cuda API.
    configure_vendor_torch_platform metax "is this a MetaX MACA container?"
    PLATFORM_VENDOR_DISTS=(torch torchvision torchaudio flash_attn)
    # Skip TensorFlow during the base sync. Model-specific pip installs can
    # still require its CPU build for data processing.
    PLATFORM_UV_SYNC_ARGS+=("--no-install-package" "tensorflow" "--no-install-package" "tensorflow_datasets")
    # scipy: the image's scipy requires numpy>=2, which the numpy<2 override
    # makes unusable (tensorboard -> tensorflow -> scipy.sparse fails on
    # np.long); pin a scipy that still accepts numpy<2.
    # ray: pin 2.47.0, whose dashboard agent starts within the raylet's
    # startup wait (2.5x can exceed it and crash the raylet). The MACA image
    # ships no ray, so it must be installed, not just resolved.
    # tensorflow: openvla==0.0.3 pins tensorflow==2.15.0, which has no
    # cp312 wheels and the MACA image interpreter is Python 3.12. Override
    # to the first TF line that ships cp312 wheels and still accepts
    # numpy<2. Keep its protobuf runtime compatible with Ray's generated code
    # throughout resolution and the final dependency installation.
    RAY_COMPAT_DEPS=("protobuf==4.25.3" "googleapis-common-protos<1.75.1")
    PLATFORM_EXCLUDE_DEPS=("tensorflow-addons")
    PLATFORM_EXTRA_OVERRIDES=("numpy<2" "scipy==1.13.1" "ray==2.47.0" "tensorflow==2.16.1")
}


# Envs that need a different torch than the project default (Isaac Sim /
# OmniGibson need 2.5.1) declare it here, so configure_platform and
# apply_torch_override re-point TORCH_VERSION, the wheel index and
# UV_TORCH_BACKEND together instead of a mid-install `uv pip install torch==...`
# that leaves a mixed torch tree. An explicit --torch always wins.
apply_env_default_torch() {
    [ -n "$TORCH_VERSION" ] && return 0
    local env_torch=""
    case "$ENV_NAME" in
        behavior) env_torch="2.5.1" ;;
        supermimic)
            case "$PLATFORM" in
                # mjlab 8bb2bc9 requires torch>=2.14.0.
                nvidia) env_torch="2.14.0" ;;
                # Community MI300X recipe with mjlab 1.2.0 / mujoco-warp 3.8.1.
                amd) env_torch="2.9.1" ;;
            esac
            ;;
        robolab) env_torch="2.7.1" ;;
        simple) env_torch="2.7.0" ;;
        robodojo) env_torch="2.7.0" ;;
        rmbench) [ -n "$MODEL" ] || env_torch="2.6.0" ;;
    esac
    if [ -n "$env_torch" ]; then
        TORCH_VERSION="$env_torch"
        echo "[install.sh] Environment '${ENV_NAME}' pins torch ${TORCH_VERSION}; overriding the project default."
    fi
}

# Envs whose torch wheels come from another index than the platform's replace
# the PLATFORM_TORCH_* settings here. It runs after configure_platform, which
# resolves the ROCm version these indexes are named after.
apply_env_torch_source() {
    case "$ENV_NAME:$PLATFORM" in
        supermimic:amd)
            # Radeon wheels carry build-specific local versions, unlike PyTorch's
            # +rocmX.Y tags. Public version pins accept those local suffixes.
            local rocm_release
            rocm_release=$(printf '%s' "$ROCM_VERSION" | cut -d. -f1,2)
            PLATFORM_TORCH_STR=""
            PLATFORM_TORCH_INDEX="https://repo.radeon.com/rocm/manylinux/rocm-rel-${rocm_release}/"
            PLATFORM_TORCH_INDEX_FORMAT="flat"
            PLATFORM_TORCH_PACKAGES=("torch" "torchvision" "triton")
            # ROCm 7.2's Radeon release pairs torch 2.9.1 with torchvision 0.24.0.
            if [ "$TORCH_VERSION" = "2.9.1" ]; then
                ENV_TORCHVISION_VERSION="0.24.0"
            fi
            ;;
    esac
}

configure_platform() {
    if [[ ! " ${SUPPORTED_PLATFORMS[*]} " =~ " $PLATFORM " ]]; then
        echo "--platform must be one of: ${SUPPORTED_PLATFORMS[*]} (got '$PLATFORM')." >&2
        exit 1
    fi

    if [ -n "$ROCM_VERSION" ] && [ "$PLATFORM" != "amd" ]; then
        echo "[install.sh] WARNING: --rocm is only meaningful with --platform amd; ignoring on platform=${PLATFORM}." >&2
        ROCM_VERSION=""
    fi

    case "$PLATFORM" in
        nvidia)  configure_nvidia ;;
        amd)     configure_amd ;;
        ascend)  configure_ascend ;;
        musa)    configure_musa ;;
        kunlun)  configure_kunlun ;;
        biren)   configure_biren ;;
        metax)   configure_metax ;;
        iluvatar) configure_iluvatar ;;
    esac
    echo "[install.sh] platform=${PLATFORM}, UV_TORCH_BACKEND=${UV_TORCH_BACKEND:-<unset>}"
}

#=======================PLATFORM EXTRAS=======================
# Per-platform post-install hooks. Each install_<platform>_extras runs after
# the target-specific case finishes (venv populated, target deps installed).
# Keep these symmetric — add platform-specific runtime libs / drivers / kernel
# packages here rather than sprinkling them through target installers.

install_nvidia_extras() {
    : # CUDA torch from PyPI works out of the box; flash-attn/apex are wired
      # into target installers where they are actually used.
}

# Triton 3.9 (ROCm 10.2) rejects autotune keys that are not kernel arguments,
# and flash-attn 2.8.3's Triton backward kernels use some. Keep only the keys
# older Triton used, so tuning is unchanged.
patch_flash_attn_triton_keys() {
    local fa_dir fa_file
    fa_dir=$(python -c 'import importlib.util as u; s = u.find_spec("flash_attn"); print(s.submodule_search_locations[0] if s else "")' 2>/dev/null) || return 0
    fa_file="${fa_dir}/flash_attn_triton_amd/bwd_prefill_onekernel.py"
    if [ -z "$fa_dir" ] || [ ! -f "$fa_file" ] || grep -q '^preprocess_autotune_keys = ' "$fa_file"; then
        return 0
    fi
    sed -i '/^(preprocess_autotune_configs, preprocess_autotune_keys), .* = get_autotune_configs()$/a\
preprocess_autotune_keys = ["ACTUAL_HEAD_DIM", "IS_VARLEN"]\
causal_autotune_keys = noncausal_autotune_keys = ["dropout_p", "ACTUAL_HEAD_DIM", "IS_VARLEN", "HQ", "HK"]' "$fa_file"
    echo "[install.sh] Limited flash-attn's Triton backward autotune keys to kernel arguments."
}

# Installs the GPU kernel packages that torch's and torchvision's device extras
# list, after the last `uv sync` (which would remove them). They are named
# because `uv pip install torch[<extra>]` skips the extra of an installed torch.
install_amd_device_packages() {
    local extras pkg_list pkgs=() index_args=()
    if ! python -c 'import importlib.metadata as m; m.version("torch")' 2>/dev/null; then
        return 0
    fi
    extras=$(amd_torch_device_extras "$(detect_amd_gfx_arch || true)")
    pkg_list=$(python - "$extras" <<'EOF'
import re
import sys
from importlib.metadata import PackageNotFoundError, requires

extras = sys.argv[1].split(",")
for dist in ("torch", "torchvision"):
    try:
        reqs = requires(dist) or []
    except PackageNotFoundError:
        continue
    for req in reqs:
        spec, _, marker = req.partition(";")
        if any(re.search(r"""extra\s*==\s*["']%s["']""" % re.escape(e), marker) for e in extras):
            print(spec.replace(" ", ""))
EOF
    )
    mapfile -t pkgs < <(printf '%s\n' "$pkg_list" | sed '/^$/d' | sort -u)
    if [ ${#pkgs[@]} -eq 0 ]; then
        echo "[install.sh] ERROR: torch lists no packages for ${extras}; set PYTORCH_ROCM_ARCH to your GPU's architecture (e.g. gfx1100)." >&2
        exit 1
    fi
    mapfile -t index_args < <(platform_index_args)
    echo "[install.sh] Installing the GPU kernels for ${extras}: ${pkgs[*]}"
    uv pip install "${index_args[@]}" "${pkgs[@]}"
}

install_amd_extras() {
    if [ "${FLASH_ATTENTION_TRITON_AMD_ENABLE:-}" = "TRUE" ]; then
        patch_flash_attn_triton_keys
    fi
    if amd_rocm_uses_amd_index "$ROCM_VERSION"; then
        install_amd_device_packages
        # Ray counts AMD GPUs with amdsmi; its 27+ wheels bundle their library.
        # torch brings triton here, so the shim below is not needed.
        uv pip install "amdsmi>=27"
        # Drop the torch constraint configure_amd added.
        rm -f "$AMD_TORCH_CONSTRAINT_FILE"
        UV_CONSTRAINT=$(echo "${UV_CONSTRAINT//${AMD_TORCH_CONSTRAINT_FILE}/}" | xargs)
        if [ -z "$UV_CONSTRAINT" ]; then
            unset UV_CONSTRAINT
        fi
        return 0
    fi
    # Some downstream packages (vllm and friends) import `triton` directly even
    # when running on ROCm. pytorch-triton-rocm provides the ROCm runtime but
    # is not importable as `triton`, so install the `triton` shim package at
    # the matching version to satisfy `import triton`. Skipping is safe if
    # pytorch-triton-rocm isn't present — that just means torch-based packages
    # haven't been installed for this target.
    local triton_ver
    triton_ver=$(python - <<'EOF' 2>/dev/null || true
try:
    import importlib.metadata as m
    print(m.version("pytorch-triton-rocm"))
except Exception:
    pass
EOF
)
    if [ -z "$triton_ver" ]; then
        echo "[install.sh] pytorch-triton-rocm not installed; skipping matching triton install."
        return 0
    fi
    echo "[install.sh] Installing triton==${triton_ver} to match pytorch-triton-rocm"
    # amdsmi binds libamd_smi.so symbols at import, so cap it at the ROCm version.
    uv pip install "triton==${triton_ver}" "amdsmi<=${ROCM_VERSION}"
}

install_ascend_extras() {
    # Ascend NPU support comes from torch-npu, a side-car package that
    # registers an NPU backend on torch import. The package version must
    # match the installed torch (torch-npu 2.X.Y → torch 2.X.Y). Skip if
    # torch isn't present (e.g. docs target), so this hook is safe to run
    # for every ascend target.
    local torch_ver
    torch_ver=$(python - <<'EOF' 2>/dev/null || true
try:
    import torch
    print(torch.__version__.split("+")[0])
except Exception:
    pass
EOF
)
    if [ -z "$torch_ver" ]; then
        echo "[install.sh] torch not installed; skipping torch-npu install."
        return 0
    fi
    # torch-npu imports a few packages at runtime (`yaml`, `decorator`) but
    # doesn't declare them in its wheel metadata, so install them explicitly.
    uv pip install pyyaml decorator
    echo "[install.sh] Installing torch-npu==${torch_ver} to match torch"
    uv pip install "torch-npu==${torch_ver}" \
        || (echo "[install.sh] Pinned torch-npu==${torch_ver} failed; falling back to latest compatible build." >&2 \
            && uv pip install torch-npu)
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        echo "source /usr/local/Ascend/ascend-toolkit/set_env.sh" >> "$VENV_DIR/bin/activate"
    fi
    # A later `uv pip install` (lerobot, GR00T extras, …) may still pull a
    # CUDA torchcodec wheel. Uninstall it when import fails so GR00T's
    # optional `import torchcodec` raises ImportError (caught) rather than
    # OSError: libnvrtc.so.13 (not caught). A wheel that does import is kept.
    if python -c "import torchcodec" >/dev/null 2>&1; then
        echo "[install.sh] torchcodec imports; keeping it."
    elif python -c "import importlib.metadata as m; m.version('torchcodec')" >/dev/null 2>&1; then
        echo "[install.sh] torchcodec is installed but does not import (likely a CUDA wheel without libnvrtc); uninstalling."
        uv pip uninstall torchcodec || true
    fi
}

install_ascend_tensorflow_pins() {
    # TF 2.21 SIGSEGVs against Ray's protobuf 6.x on Ascend. Shared by every
    # embodied model whose install pulls TensorFlow (GR00T, StarVLA, …).
    [ "$PLATFORM" = "ascend" ] || return 0
    echo "[install.sh] Applying Ascend TensorFlow compatibility pins"
    uv pip install -r "$SCRIPT_DIR/embodied/models/ascend/tensorflow.txt"
}

# A vendor-torch platform has nothing to install; fail here rather than
# mid-training when the image lacks torch or its device extension, then drop
# the CUDA wheels that the resolution pulled in.
#
# Args:
#   $1: device extension module, e.g. torch_musa; its device API is torch.musa.
#   $2: hint printed when torch or the extension is missing.
#   $3: hint printed when the extension reports no device.
install_vendor_torch_extras() {
    # An empty module means the vendor torch is CUDA-API-compatible and has no
    # sidecar import. The device check then uses torch.cuda.
    VENDOR_MODULE="$1" MISSING_HINT="$2" NO_DEVICE_HINT="$3" PLATFORM="$PLATFORM" python - <<'EOF'
import importlib
import importlib.metadata as metadata
import os
import sys

platform = os.environ["PLATFORM"]
module = os.environ["VENDOR_MODULE"]
device = module.removeprefix("torch_") if module else "cuda"

# Checkable without a device, unlike `import torch`.
missing = []
for name in ("torch",) if not module else ("torch", module):
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        missing.append(name)
if missing:
    print(
        f"[install.sh] --platform {platform} requires "
        f"{' and '.join(missing)} to be installed for the image's interpreter. "
        f"{os.environ['MISSING_HINT']}",
        file=sys.stderr,
    )
    sys.exit(1)

# Only possible where a device is visible, i.e. not in a docker build.
try:
    import torch

    if module:
        importlib.import_module(module)
    available = getattr(torch, device).is_available()
except Exception as exc:
    print(
        f"[install.sh] {platform}: torch {metadata.version('torch')} present; "
        f"skipping the device check ({type(exc).__name__}). This is expected "
        "during a docker build.",
        file=sys.stderr,
    )
else:
    if available:
        print(
            f"[install.sh] {platform}: torch {torch.__version__}, "
            f"{getattr(torch, device).device_count()} device(s)"
        )
    elif module:
        print(
            f"[install.sh] WARNING: {module} is installed but reports no "
            f"available {device.upper()} device. {os.environ['NO_DEVICE_HINT']}",
            file=sys.stderr,
        )
    else:
        print(
            f"[install.sh] WARNING: {os.environ['NO_DEVICE_HINT']}",
            file=sys.stderr,
        )
EOF

    # nvidia-* CUDA wheels can pull an upstream CUDA torch in behind a vendor
    # build. nvidia-ml-py is a pure-python NVML binding others import
    # defensively, so keep it. Names change between torch releases, so match
    # by prefix.
    local cuda_pkgs
    cuda_pkgs=$(uv pip list --format json 2>/dev/null \
        | grep -oE '"name":"[^"]+"' \
        | sed -e 's/^"name":"//' -e 's/"$//' \
        | grep -E '^(nvidia|cuda)[-_]' \
        | grep -vx 'nvidia-ml-py' \
        | tr '\n' ' ' || true)
    if [ -n "$cuda_pkgs" ]; then
        echo "[install.sh] ${PLATFORM}: removing CUDA-only wheels: ${cuda_pkgs}"
        # shellcheck disable=SC2086
        uv pip uninstall $cuda_pkgs || true
    fi
}

install_iluvatar_extras() {
    install_vendor_torch_extras "" \
        "Install the vendor CoreX PyTorch for this Python before install.sh." \
        "CoreX torch is installed but torch.cuda reports no device."
}

install_musa_extras() {
    install_vendor_torch_extras torch_musa \
        "Run this inside a Moore Threads training-suite container." \
        "At runtime that means the container was started without \`--runtime=mthreads\`."
}

install_biren_extras() {
    install_vendor_torch_extras torch_supa \
        "Run this inside a SUPA runtime image or activate its vendor environment." \
        "At runtime that means no SUPA device is visible to the container."
}

install_kunlun_extras() {
    # Nothing to install; validate the vendor environment after dependency setup.
    python - "$TORCH_VERSION" <<'EOF'
import importlib
import sys

import torch

expected = sys.argv[1]
actual = torch.__version__.split("+", 1)[0]
if actual != expected:
    raise SystemExit(
        f"[install.sh] kunlun: vendor torch changed during environment setup: "
        f"expected {expected}, found {torch.__version__}."
    )

try:
    importlib.import_module("torch_xmlir")
except Exception as exc:
    raise SystemExit(
        f"[install.sh] kunlun: torch_xmlir is not importable: {type(exc).__name__}: {exc}"
    )

try:
    available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if available else 0
except Exception as exc:
    print(
        f"[install.sh] kunlun: skipping device check ({type(exc).__name__}: {exc}); "
        "this is allowed during Docker build and must be checked at runtime.",
        file=sys.stderr,
    )
else:
    if available:
        print(f"[install.sh] kunlun: torch {torch.__version__}, {device_count} device(s)")
    else:
        print(
            "[install.sh] kunlun: torch_xmlir imported but no device is visible; "
            "this is allowed during Docker build and must be checked at runtime.",
            file=sys.stderr,
        )
EOF
}

install_metax_extras() {
    # pymxsml is an optional SML binding shipped with the MACA SDK; the
    # MetaxGPUManager falls back to parsing mx-smi when it is missing.
    if ! python -c "import pymxsml" >/dev/null 2>&1; then
        if compgen -G "/opt/maca/share/mxsml/pymxsml-*.whl" >/dev/null; then
            echo "[install.sh] metax: installing pymxsml from the MACA SDK."
            pip3 install /opt/maca/share/mxsml/pymxsml-*.whl \
                || echo "[install.sh] metax: WARNING: pymxsml install failed; mx-smi fallback will be used." >&2
        else
            echo "[install.sh] metax: pymxsml wheel not found under /opt/maca/share/mxsml; mx-smi fallback will be used." >&2
        fi
    fi

    # Nothing else to install; just fail here rather than mid-training.
    python - <<'EOF'
import importlib.metadata as metadata
import sys

# Checkable without a device, unlike `import torch`.
try:
    metadata.distribution("torch")
except metadata.PackageNotFoundError:
    print(
        "[install.sh] --platform metax requires torch to be installed for "
        "the image's interpreter. Run this inside a MetaX MACA container.",
        file=sys.stderr,
    )
    sys.exit(1)

# The image's torch is CUDA-API-compatible, so the device check goes
# through the standard torch.cuda interface.
# Only possible where a device is visible, i.e. not in a docker build.
try:
    import torch

    available = torch.cuda.is_available()
except Exception as exc:
    print(
        f"[install.sh] metax: torch {metadata.version('torch')} present; "
        f"skipping the device check ({type(exc).__name__}). This is expected "
        "during a docker build.",
        file=sys.stderr,
    )
else:
    if available:
        print(
            f"[install.sh] metax: torch {torch.__version__}, "
            f"{torch.cuda.device_count()} device(s)"
        )
    else:
        print(
            "[install.sh] WARNING: torch is installed but reports no "
            "available MetaX device. At runtime that means the container "
            "was started without the MetaX container runtime.",
            file=sys.stderr,
        )
EOF

    # These are renamed between torch releases (nvidia-cuda-runtime-cu12 ->
    # nvidia-cuda-runtime -> ...), so sweep by prefix. nvidia-ml-py is a
    # pure-python NVML binding others import defensively, so keep it. Any
    # package whose version carries a '+metax...' local tag is a
    # MetaX-adapted build from the base image and must never be removed.
    local cuda_pkgs
    cuda_pkgs=$(uv pip list --format json 2>/dev/null \
        | python -c '
import json
import re
import sys

for pkg in json.load(sys.stdin):
    name, version = pkg["name"], pkg["version"]
    if "metax" in version.lower():
        continue
    if re.match(r"^(nvidia|cuda)[-_]", name) and name != "nvidia-ml-py":
        print(name)
' \
        | tr '\n' ' ' || true)
    if [ -n "$cuda_pkgs" ]; then
        echo "[install.sh] metax: removing CUDA-only wheels: ${cuda_pkgs}"
        # shellcheck disable=SC2086
        uv pip uninstall $cuda_pkgs || true
    fi
}

install_platform_extras() {
    case "$PLATFORM" in
        nvidia)  install_nvidia_extras ;;
        amd)     install_amd_extras ;;
        ascend)  install_ascend_extras ;;
        musa)    install_musa_extras ;;
        kunlun)  install_kunlun_extras ;;
        biren)   install_biren_extras ;;
        metax)   install_metax_extras ;;
        iluvatar) install_iluvatar_extras ;;
    esac
}

PYPROJECT_FILE="$(dirname "$SCRIPT_DIR")/pyproject.toml"
PYPROJECT_BACKUP=""

restore_pyproject() {
    if [ -n "$PYPROJECT_BACKUP" ] && [ -f "$PYPROJECT_BACKUP" ]; then
        mv -f "$PYPROJECT_BACKUP" "$PYPROJECT_FILE"
        PYPROJECT_BACKUP=""
    fi
}

AGENTIC_DEFAULT_ENGINE="sglang"
# agentic is validated with 0.5.12.post1 (torch 2.11); embodied `--engine sglang` uses 0.5.19 (torch 2.13).
AGENTIC_DEFAULT_SGLANG_VERSION="0.5.12.post1"
EMBODIED_SGLANG_VERSION="0.5.19"

agentic_latest_version() {
    ls "$SCRIPT_DIR/agentic/" 2>/dev/null \
        | sed -nE "s/^$1_(.*)_(cu1[23])\.txt\$/\1/p" \
        | sort -Vu \
        | tail -n1
}

effective_engine() {
    printf '%s\n' "${ENGINE:-$AGENTIC_DEFAULT_ENGINE}"
}

effective_engine_version() {
    local engine
    engine=$(effective_engine)
    case "$engine" in
        sglang) printf '%s\n' "${SGLANG_VERSION:-$AGENTIC_DEFAULT_SGLANG_VERSION}" ;;
        vllm)   printf '%s\n' "${VLLM_VERSION:-$(agentic_latest_version vllm)}" ;;
    esac
}

# Torch an SGLang release is built against ("-": the project default).
sglang_torch_version() {
    case "$1" in
        0.4.6.post5) echo "2.6.0" ;;
        0.5.2|0.5.4) echo "2.8.0" ;;
        0.5.19)      echo "2.13.0" ;;
        0.5.22)      echo "2.14.1" ;;
        *)           echo "-" ;;
    esac
}

agentic_torch_for_engine() {
    case "$(effective_engine):$(effective_engine_version)" in
        sglang:*)   sglang_torch_version "$(effective_engine_version)" ;;
        vllm:0.8.5) echo "2.6.0" ;;
        *)          echo "-" ;;
    esac
}

engine_uses_mcore018_stack() {
    local torch_ver
    torch_ver=$(agentic_torch_for_engine)
    [ "$torch_ver" = "-" ] || [ "$torch_ver" = "2.14.1" ]
}

agentic_cuda_line() {
    case "${PLATFORM_CUDA_TAG:-}" in
        cu13*) echo "cu13" ;;
        *)     echo "cu12" ;;
    esac
}

agentic_requirements_file() {
    # $1 = engine (sglang|vllm|phyai), $2 = version
    local line path
    line=$(agentic_cuda_line)
    path="$SCRIPT_DIR/agentic/$1_$2_${line}.txt"
    if [ ! -f "$path" ]; then
        echo "[install.sh] ERROR: no $1 $2 build for ${line}. Available:" >&2
        ls "$SCRIPT_DIR/agentic/" | sed -nE "s/^$1_(.*)_(cu1[23])\.txt$/  $1 \1 (\2)/p" >&2
        exit 1
    fi
    printf '%s\n' "$path"
}

platform_index_args() {
    if [ -n "${PLATFORM_TORCH_INDEX:-}" ]; then
        printf '%s\n' --extra-index-url "$PLATFORM_TORCH_INDEX" --index-strategy unsafe-best-match
    fi
}

install_engine_requirements() {
    local req="$1" engine_specs engine_req pip_req="$1" rewritten_req=""
    engine_specs=$(sed -n 's/^# engine: //p' "$req")
    local index_args=()
    mapfile -t index_args < <(platform_index_args)
    # git insteadOf does not cover direct wheel URLs, so prefix them here.
    if [ -n "$GITHUB_PREFIX" ] && grep -q 'https://github.com/' "$req"; then
        rewritten_req=$(mktemp)
        local req_dir
        req_dir="$(cd "$(dirname "$req")" && pwd)"
        sed -e "s|https://github.com/|${GITHUB_PREFIX}https://github.com/|g" \
            -e "s|^-r  *\\([^/].*\\)|-r ${req_dir}/\\1|" \
            "$req" > "$rewritten_req"
        pip_req="$rewritten_req"
    fi
    # Keep the venv's already-installed torch stack pinned so extra-index
    # resolution cannot silently downgrade torch/torchvision/triton.
    local constraint_file="" constraint_args=()
    constraint_file=$(mktemp)
    PLATFORM_TORCH_INDEX="${PLATFORM_TORCH_INDEX:-}" python - <<'EOF' > "$constraint_file"
import importlib.metadata as md
import os

has_torch_index = bool(os.environ.get("PLATFORM_TORCH_INDEX"))
for pkg in ("torch", "torchvision", "torchaudio", "torchcodec", "triton"):
    try:
        ver = md.version(pkg)
    except md.PackageNotFoundError:
        continue
    if not has_torch_index and "+" in ver:
        ver = ver.split("+", 1)[0]
    print(f"{pkg}=={ver}")
EOF
    if [ -s "$constraint_file" ]; then
        constraint_args=(-c "$constraint_file")
    fi
    env -u UV_TORCH_BACKEND uv pip install "${index_args[@]}" "${constraint_args[@]}" -r "$pip_req"
    rm -f "$constraint_file"
    [ -n "$rewritten_req" ] && rm -f "$rewritten_req"
    if [ -n "$engine_specs" ]; then
        engine_req=$(mktemp)
        printf '%s\n' "$engine_specs" > "$engine_req"
        # Same as the requirements file above: a direct wheel URL is not rewritten
        # by git insteadOf.
        if [ -n "$GITHUB_PREFIX" ]; then
            sed -i "s|https://github.com/|${GITHUB_PREFIX}https://github.com/|g" "$engine_req"
        fi
        env -u UV_TORCH_BACKEND uv pip install "${index_args[@]}" --no-deps -r "$engine_req"
        rm -f "$engine_req"
    fi
}

# Installs SGLang $1 for the CUDA line, then the extras named by the other args.
install_sglang() {
    local version="$1" extra extra_req
    shift
    install_engine_requirements "$(agentic_requirements_file sglang "$version")"
    for extra in "$@"; do
        extra_req="$SCRIPT_DIR/agentic/sglang_${version}_${extra}.txt"
        if [ ! -f "$extra_req" ]; then
            echo "[install.sh] ERROR: sglang ${version} has no '${extra}' requirements (${extra_req})." >&2
            exit 1
        fi
        install_engine_requirements "$extra_req"
    done
    echo "[install.sh] Installed sglang ${version}${*:+ with extras: $*} for $(agentic_cuda_line)."
}

derive_torchcodec_spec() {
    local tmaj="$1" tmin="$2"
    [ "$tmaj" = "2" ] || { echo ""; return 0; }
    case "$tmin" in
        6)  echo "torchcodec==0.2" ;;
        7)  echo "torchcodec>=0.3,<0.6" ;;
        8)  echo "torchcodec>=0.6,<0.8" ;;
        9)  echo "torchcodec>=0.8,<0.10" ;;
        10) echo "torchcodec>=0.10,<0.11" ;;
        11) echo "torchcodec>=0.11,<0.12" ;;
        *)
            if [ "$tmin" -le 5 ] 2>/dev/null; then
                echo "torchcodec==0.1"
            elif [ "$tmin" -ge 12 ] 2>/dev/null; then
                echo "torchcodec>=0.12"
            else
                echo ""
            fi
            ;;
    esac
}

VLLM_VERSION=""

apply_agentic_torch_default() {
    [ "$TARGET" = "agentic" ] || return 0
    local torch_ver
    torch_ver=$(agentic_torch_for_engine)
    if [ "$torch_ver" = "2.13.0" ]; then
        echo "[install.sh] $(effective_engine) $(effective_engine_version) runs on torch ${torch_ver}, which the agentic Megatron stack is not built for; it is installed by 'embodied --engine sglang'." >&2
        exit 1
    fi
    # --torch wins; on AMD, configure_amd derives torch from the ROCm version.
    [ -z "$TORCH_VERSION" ] || return 0
    [ "$PLATFORM" != "amd" ] || return 0
    [ "$torch_ver" != "-" ] || return 0
    TORCH_VERSION="$torch_ver"
    echo "[install.sh] agentic: $(effective_engine) $(effective_engine_version) needs torch ${TORCH_VERSION}; pinning it (pass --torch to override)."
}

# Pins the torch a model's engine is built against; --torch wins.
apply_model_default_torch() {
    [ "$TARGET" = "embodied" ] || return 0
    [ -z "$TORCH_VERSION" ] || return 0
    local model_torch="-"
    if [ "$ENGINE" = "sglang" ]; then
        model_torch=$(sglang_torch_version "${SGLANG_VERSION:-$EMBODIED_SGLANG_VERSION}")
    else
        case "$MODEL" in
            openpi)
                if [ "$ENV_NAME" = "yam" ] || [ "$ENV_NAME" = "arx5" ] || [ "$ENV_NAME" = "ur5e" ] || [ "$ENV_NAME" = "rmbench" ]; then
                    # OpenPI 0.1.1 requires torch 2.7.1; sync its matching vision/codec stack.
                    model_torch="2.7.1"
                fi
                ;;
        esac
    fi
    [ "$model_torch" != "-" ] || return 0
    TORCH_VERSION="$model_torch"
    echo "[install.sh] Embodied target (${MODEL:-env-only}${ENGINE:+, engine=${ENGINE}}) pins torch ${TORCH_VERSION}; overriding the project default (pass --torch to override)."
}

# Succeeds when torch $1 (2.Y.Z) needs setuptools>=77.0.3 (torch >= 2.14).
torch_needs_setuptools77() {
    local tmaj tmin _rest
    IFS='.' read -r tmaj tmin _rest <<< "$1"
    [[ "$tmaj" =~ ^[0-9]+$ ]] && [[ "$tmin" =~ ^[0-9]+$ ]] || return 1
    [ "$tmaj" -gt 2 ] || { [ "$tmaj" -eq 2 ] && [ "$tmin" -ge 14 ]; }
}

apply_torch_override() {
    # Fires when --torch is given (rewrite versions), PLATFORM_TORCH_STR is
    # non-empty (append a PEP 440 local segment so uv picks the platform-specific
    # wheel rather than PyPI's CUDA build), PLATFORM_TORCH_INDEX is non-empty
    # (route torch* through a dedicated index for `uv sync`, which doesn't honor
    # UV_TORCH_BACKEND), PLATFORM_RELAX_TORCHCODEC is set (rewrite the
    # torchcodec pin for non-x86_64 / non-CUDA torch combos), or
    # PLATFORM_EXTRA_OVERRIDES has entries (insert extra override pins).

    local _eff_torch="${TORCH_VERSION}"
    if [ -z "$_eff_torch" ] && [ -f "$PYPROJECT_FILE" ]; then
        _eff_torch=$(sed -nE 's/.*"torch==([^"+]+).*".*/\1/p' "$PYPROJECT_FILE" | head -1)
    fi
    local _torchcodec_spec="" _cur_torchcodec=""
    if [ -n "$PLATFORM_TORCHCODEC_SPEC" ]; then
        _torchcodec_spec="$PLATFORM_TORCHCODEC_SPEC"
    elif [ -n "$_eff_torch" ]; then
        local _tmaj _tmin _tpatch
        IFS='.' read -r _tmaj _tmin _tpatch <<< "$_eff_torch"
        _torchcodec_spec=$(derive_torchcodec_spec "$_tmaj" "$_tmin")
    fi
    if torch_needs_setuptools77 "$_eff_torch" \
        && [[ ! " ${ENV_OVERRIDE_REPLACEMENTS[*]} " =~ " setuptools" ]]; then
        # torch 2.14 requires setuptools>=77.0.3, above the project-wide
        # setuptools<75.9 override; setuptools 82 removes pkg_resources.
        ENV_OVERRIDE_REPLACEMENTS+=("setuptools>=77.0.3,<82")
    fi
    if [ -f "$PYPROJECT_FILE" ]; then
        _cur_torchcodec=$(sed -nE 's/.*"(torchcodec[<>=!][^"]*)".*/\1/p' "$PYPROJECT_FILE" | head -1)
    fi
    if [ -n "$_torchcodec_spec" ] && [ "$_torchcodec_spec" != "$_cur_torchcodec" ]; then
        PLATFORM_RELAX_TORCHCODEC=1
    fi

    local needs_torch_rewrite=0
    if [ -n "$TORCH_VERSION" ] || [ -n "$PLATFORM_TORCH_STR" ] || [ -n "$PLATFORM_TORCH_INDEX" ]; then
        needs_torch_rewrite=1
    fi
    if [ "$needs_torch_rewrite" -eq 0 ] \
        && [ "$PLATFORM_RELAX_TORCHCODEC" -ne 1 ] \
        && [ ${#PLATFORM_EXTRA_OVERRIDES[@]} -eq 0 ] \
        && [ ${#ENV_OVERRIDE_REPLACEMENTS[@]} -eq 0 ] \
        && [ ${#PLATFORM_EXTRA_CONSTRAINTS[@]} -eq 0 ] \
        && [ ${#PLATFORM_EXCLUDE_DEPS[@]} -eq 0 ] \
        && [ ${#PLATFORM_UV_ENVIRONMENTS[@]} -eq 0 ]; then
        return 0
    fi

    if [ ! -f "$PYPROJECT_FILE" ]; then
        echo "Cannot locate pyproject.toml at $PYPROJECT_FILE" >&2
        exit 1
    fi

    PYPROJECT_BACKUP="${PYPROJECT_FILE}.rlinf-torch-bak.$$"
    cp "$PYPROJECT_FILE" "$PYPROJECT_BACKUP"
    trap 'restore_pyproject' EXIT INT TERM HUP

    if [ "$PLATFORM_RELAX_TORCHCODEC" -eq 1 ] && [ -n "$_torchcodec_spec" ]; then
        sed -i -E "s/\"torchcodec[<>=!][^\"]*\"/\"${_torchcodec_spec}\"/" "$PYPROJECT_FILE"
        echo "[install.sh] Set torchcodec override to ${_torchcodec_spec} for torch ${_eff_torch}"
    fi

    # Replace the default protobuf override rather than adding a conflicting
    # second pin. The same policy is enforced after all model/env installs.
    sed -i -E '/^override-dependencies = \[/,/^\]/ { /"protobuf[<>=!]/d; }' "$PYPROJECT_FILE"
    local replacement
    for replacement in "${ENV_OVERRIDE_REPLACEMENTS[@]}"; do
        sed -i -E "/^override-dependencies = \\[/,/^\\]/ { /\"${replacement%%[<>=!~;]*}[<>=!~]/d; }" "$PYPROJECT_FILE"
    done
    local extra_overrides=("${RAY_COMPAT_DEPS[@]}" "${PLATFORM_EXTRA_OVERRIDES[@]}" "${ENV_OVERRIDE_REPLACEMENTS[@]}")
    if [ ${#extra_overrides[@]} -gt 0 ]; then
        # Insert each extra override right after the opening bracket of the
        # override-dependencies array. Done in reverse so the final order
        # matches the array order. The trap restores the original on exit.
        local i
        for (( i=${#extra_overrides[@]}-1; i>=0; i-- )); do
            local entry="${extra_overrides[i]}"
            sed -i "/^override-dependencies = \\[\$/a\\    \"${entry}\"," "$PYPROJECT_FILE"
        done
        echo "[install.sh] Added override-dependencies entries: ${extra_overrides[*]}"
    fi

    if [ ${#PLATFORM_EXTRA_CONSTRAINTS[@]} -gt 0 ]; then
        if grep -q '^constraint-dependencies = \[' "$PYPROJECT_FILE"; then
            local k
            for (( k=${#PLATFORM_EXTRA_CONSTRAINTS[@]}-1; k>=0; k-- )); do
                local entry="${PLATFORM_EXTRA_CONSTRAINTS[k]}"
                sed -i "/^constraint-dependencies = \\[\$/a\\    \"${entry}\"," "$PYPROJECT_FILE"
            done
        else
            local joined=""
            local entry
            for entry in "${PLATFORM_EXTRA_CONSTRAINTS[@]}"; do
                joined="${joined}${joined:+, }\"${entry}\""
            done
            sed -i "/^override-dependencies = \\[\$/i constraint-dependencies = [${joined}]" "$PYPROJECT_FILE"
        fi
        echo "[install.sh] Added constraint-dependencies entries: ${PLATFORM_EXTRA_CONSTRAINTS[*]}"
    fi

    if [ ${#PLATFORM_EXCLUDE_DEPS[@]} -gt 0 ]; then
        # Unlike override-dependencies, exclude-dependencies makes the resolver
        # ignore the package entirely (no wheel lookup). Insert each entry after
        # the opening bracket, in reverse so the final order matches the array
        # order. The trap restores the original on exit.
        if grep -q '^exclude-dependencies = \[' "$PYPROJECT_FILE"; then
            local j
            for (( j=${#PLATFORM_EXCLUDE_DEPS[@]}-1; j>=0; j-- )); do
                local entry="${PLATFORM_EXCLUDE_DEPS[j]}"
                sed -i "/^exclude-dependencies = \\[\$/a\\    \"${entry}\"," "$PYPROJECT_FILE"
            done
        else
            # No exclude-dependencies array yet; create one just above
            # override-dependencies so [tool.uv] stays grouped.
            local joined=""
            local entry
            for entry in "${PLATFORM_EXCLUDE_DEPS[@]}"; do
                joined="${joined}${joined:+, }\"${entry}\""
            done
            sed -i "/^override-dependencies = \\[\$/i exclude-dependencies = [${joined}]" "$PYPROJECT_FILE"
        fi
        echo "[install.sh] Added exclude-dependencies entries: ${PLATFORM_EXCLUDE_DEPS[*]}"
    fi

    if [ ${#PLATFORM_UV_ENVIRONMENTS[@]} -gt 0 ]; then
        local joined="" entry
        for entry in "${PLATFORM_UV_ENVIRONMENTS[@]}"; do
            joined="${joined}${joined:+, }\"${entry}\""
        done
        sed -i "/^override-dependencies = \\[\$/i environments = [${joined}]" "$PYPROJECT_FILE"
        echo "[install.sh] Limited uv resolution to environments: ${PLATFORM_UV_ENVIRONMENTS[*]}"
    fi

    if [ "$needs_torch_rewrite" -eq 0 ]; then
        echo "[install.sh] Original pyproject.toml will be restored on exit."
        return 0
    fi

    local torch_version torchvision_version torchaudio_version
    if [ -n "$TORCH_VERSION" ]; then
        local torch_major torch_minor torch_patch
        IFS='.' read -r torch_major torch_minor torch_patch <<< "$TORCH_VERSION"
        if [ "$torch_major" != "2" ] || [ -z "$torch_minor" ] || [ -z "$torch_patch" ]; then
            echo "--torch must be of form 2.Y.Z (got '$TORCH_VERSION')." >&2
            exit 1
        fi
        case "$torch_minor$torch_patch" in
            *[!0-9]*)
                echo "--torch components must be numeric (got '$TORCH_VERSION')." >&2
                exit 1
                ;;
        esac
        local tv_minor=$((torch_minor + 15))
        torch_version="$TORCH_VERSION"
        torchvision_version="0.${tv_minor}.${torch_patch}"
        torchaudio_version="$TORCH_VERSION"
        # torchaudio's last release is 2.11.0; newer torch keeps it.
        if [ "$torch_minor" -ge 12 ]; then
            torchaudio_version="2.11.0"
        fi
    else
        # Reuse the public versions already pinned in pyproject.toml, stripping
        # any pre-existing local segment so PLATFORM_TORCH_STR can be re-applied cleanly.
        torch_version=$(sed -nE 's/.*"torch==([^"+]+).*".*/\1/p' "$PYPROJECT_FILE" | head -1)
        torchvision_version=$(sed -nE 's/.*"torchvision==([^"+]+).*".*/\1/p' "$PYPROJECT_FILE" | head -1)
        torchaudio_version=$(sed -nE 's/.*"torchaudio==([^"+]+).*".*/\1/p' "$PYPROJECT_FILE" | head -1)
        if [ -z "$torch_version" ] || [ -z "$torchvision_version" ] || [ -z "$torchaudio_version" ]; then
            echo "Could not parse existing torch/torchvision/torchaudio pins from $PYPROJECT_FILE" >&2
            exit 1
        fi
    fi

    if [ -n "$PLATFORM_TORCHVISION_VERSION" ]; then
        torchvision_version="$PLATFORM_TORCHVISION_VERSION"
    fi
    if [ -n "$PLATFORM_TORCHAUDIO_VERSION" ]; then
        torchaudio_version="$PLATFORM_TORCHAUDIO_VERSION"
    fi
    if [ -n "$ENV_TORCHVISION_VERSION" ]; then
        torchvision_version="$ENV_TORCHVISION_VERSION"
    fi

    local torch_pin="${torch_version}${PLATFORM_TORCH_STR}"
    local torchvision_pin="${torchvision_version}${PLATFORM_TORCH_STR}"
    local torchaudio_pin="${torchaudio_version}${PLATFORM_TORCH_STR}"

    sed -i \
        -e "s/\"torch==[^\"]*\"/\"torch==${torch_pin}\"/" \
        -e "s/\"torchvision==[^\"]*\"/\"torchvision==${torchvision_pin}\"/" \
        -e "s/\"torchaudio==[^\"]*\"/\"torchaudio==${torchaudio_pin}\"/" \
        "$PYPROJECT_FILE"

    echo "[install.sh] Patched pyproject.toml override-dependencies: torch==${torch_pin}, torchvision==${torchvision_pin}, torchaudio==${torchaudio_pin}"

    if [ -n "$PLATFORM_TORCH_INDEX" ]; then
        # `uv sync` does not honor UV_TORCH_BACKEND for resolution, so register
        # the platform-specific wheel index and pin every torch-family package
        # to it. `explicit = true` keeps unrelated packages (e.g. cmake) from
        # being shadowed by stale copies on the PyTorch index. Because
        # [tool.uv.sources] only applies to direct deps, also promote each
        # mapped package to a direct dep in [project.dependencies] (skipping
        # any already declared there). Appended to the file so the existing
        # trap restores the original on exit.
        for pkg in "${PLATFORM_TORCH_PACKAGES[@]}"; do
            if sed -n '/^dependencies = \[/,/^\]/p' "$PYPROJECT_FILE" \
                | grep -qE "^[[:space:]]*\"${pkg}\\b"; then
                continue
            fi
            sed -i "/^dependencies = \\[\$/a\\    \"${pkg}\"," "$PYPROJECT_FILE"
        done

        {
            echo ""
            echo "[[tool.uv.index]]"
            echo "name = \"pytorch-platform\""
            echo "url = \"${PLATFORM_TORCH_INDEX}\""
            if [ "$PLATFORM_TORCH_INDEX_FORMAT" = "flat" ]; then
                echo 'format = "flat"'
            fi
            echo "explicit = true"
            echo ""
            echo "[tool.uv.sources]"
            for pkg in "${PLATFORM_TORCH_PACKAGES[@]}"; do
                echo "${pkg} = { index = \"pytorch-platform\" }"
            done
        } >> "$PYPROJECT_FILE"
        echo "[install.sh] Routed ${PLATFORM_TORCH_PACKAGES[*]} through index ${PLATFORM_TORCH_INDEX} (explicit; promoted to direct deps as needed)"
    fi

    echo "[install.sh] Original pyproject.toml will be restored on exit."
}

install_uv() {
    # Ensure uv is installed
    if ! command -v uv &> /dev/null; then
        echo "uv command not found. Installing uv..."
        # Check if pip is available
        if ! command -v pip &> /dev/null; then
            echo "pip command not found. Please install pip first." >&2
            exit 1
        fi
        pip_failed=0
        pip install uv || pip_failed=1
        if [ $pip_failed -eq 1 ]; then
            echo "Cannot install uv via pip. Installing uv using installer script..."
            if ! command -v wget &> /dev/null; then
                echo "wget command not found. Please install wget first." >&2
                exit 1
            fi
            
            # If uv already exists in ~/.local/bin, use it
            if [ -f ~/.local/bin/uv ]; then
                echo "uv already exists in ~/.local/bin. Using it..."
            else
                wget -qO- https://astral.sh/uv/install.sh | sh
            fi
            export PATH="$HOME/.local/bin:$PATH"
        fi
    fi
}

setup_mirror() {
    remove_stale_github_mirror_rule
    if [ "$USE_MIRRORS" -eq 1 ]; then
        export USE_MIRRORS
        export GITHUB_PREFIX="${GITHUB_PREFIX:-https://gh-proxy.com/}"
        # Every user appends a URL to the prefix, so add the trailing slash if
        # it is missing: https://gh-proxy.org works like https://gh-proxy.org/.
        export GITHUB_PREFIX="${GITHUB_PREFIX%/}/"
        export UV_PYTHON_INSTALL_MIRROR=${GITHUB_PREFIX}https://github.com/astral-sh/python-build-standalone/releases/download
        export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
        export HF_ENDPOINT=https://hf-mirror.com
        # Scope the GitHub rewrite to this process and its children through git's
        # environment config, so no global state is left behind on any exit path.
        local idx="${GIT_CONFIG_COUNT:-0}"
        export "GIT_CONFIG_KEY_${idx}=url.${GITHUB_PREFIX}github.com/.insteadOf"
        export "GIT_CONFIG_VALUE_${idx}=https://github.com/"
        export GIT_CONFIG_COUNT=$((idx + 1))
    else
        GITHUB_PREFIX=""
    fi
}

# Older install.sh versions wrote the mirror rewrite to ~/.gitconfig and lost the
# cleanup trap, so the rule outlived the install. Remove any such leftover.
remove_stale_github_mirror_rule() {
    command -v git >/dev/null 2>&1 || return 0
    local key value
    while read -r key value; do
        [ "$value" = "https://github.com/" ] || continue
        [ "$key" = "url.https://github.com/.insteadof" ] && continue
        echo "[install.sh] Removing stale global git rule left by a previous mirror install: ${key} = ${value}"
        git config --global --unset-all "$key" '^https://github\.com/$' || true
    done < <(git config --global --get-regexp '^url\..*github\.com/\.insteadof$' 2>/dev/null || true)
}

# uv venv only fetches a missing interpreter when automatic downloads are on.
# Install it explicitly so hosts with python-downloads = "manual" still work.
ensure_uv_python() {
    [ "${UV_PYTHON_PREFERENCE:-}" = "only-system" ] && return 0
    uv python find "$PYTHON_VERSION" >/dev/null 2>&1 && return 0
    local bin_args=()
    uv python install --help 2>/dev/null | grep -q -- "--no-bin" && bin_args=(--no-bin)
    echo "[install.sh] Python ${PYTHON_VERSION} not found; installing it with uv..."
    uv python install "${bin_args[@]}" "$PYTHON_VERSION" || \
        echo "[install.sh] WARNING: uv could not install Python ${PYTHON_VERSION}; the venv step will fail." >&2
}

create_or_activate_venv() {
    local required_python_mm
    required_python_mm="$(echo "$PYTHON_VERSION" | awk -F. '{print $1"."$2}')"
    local venv_args=()
    if [ "$PLATFORM_SYSTEM_SITE_PACKAGES" -eq 1 ]; then
        venv_args+=("--system-site-packages")
    fi

    if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
        echo "Found existing venv at $VENV_DIR; validating Python version compatibility..."
        # shellcheck disable=SC1090
        source "$VENV_DIR/bin/activate"

        local active_python_mm
        active_python_mm="$(python - <<'EOF'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
EOF
)"

        if [ "$active_python_mm" != "$required_python_mm" ]; then
            echo "Venv Python version mismatch: required ${required_python_mm}.x (from PYTHON_VERSION=${PYTHON_VERSION}), found ${active_python_mm}.x. Recreating venv..." >&2
            deactivate || true
            rm -rf "$VENV_DIR"

            # Create new venv
            install_uv
            ensure_uv_python
            uv venv "$VENV_DIR" --python "$PYTHON_VERSION" "${venv_args[@]}"
            # shellcheck disable=SC1090
            source "$VENV_DIR/bin/activate"
        elif [ "$PLATFORM_SYSTEM_SITE_PACKAGES" -eq 1 ] \
            && ! grep -qi '^include-system-site-packages = true$' "$VENV_DIR/pyvenv.cfg"; then
            echo "Venv at $VENV_DIR does not expose system site-packages, which platform=${PLATFORM} needs; recreating..." >&2
            deactivate || true
            rm -rf "$VENV_DIR"

            install_uv
            ensure_uv_python
            uv venv "$VENV_DIR" --python "$PYTHON_VERSION" "${venv_args[@]}"
            # shellcheck disable=SC1090
            source "$VENV_DIR/bin/activate"
        else
            echo "Reusing existing venv at $VENV_DIR"
            install_uv
        fi
    else
        # Create new venv
        install_uv
        ensure_uv_python
        uv venv "$VENV_DIR" --python "$PYTHON_VERSION" "${venv_args[@]}"
        # shellcheck disable=SC1090
        source "$VENV_DIR/bin/activate"
    fi
}

create_and_sync_venv() {
    create_or_activate_venv
    if [ -n "$PLATFORM_VENV_HOOK" ]; then
        "$PLATFORM_VENV_HOOK"
    fi
    # Diffusion installs Paddle outside the project dependency set.
    local sync_args=()
    if [ "$MODEL" = "diffusion" ]; then
        sync_args+=(--inexact)
    fi
    uv sync --active "${sync_args[@]}" "${PLATFORM_UV_SYNC_ARGS[@]}" --no-install-project
}

install_flash_attn() {
    local flash_ver="2.7.4.post1"

    if [ "$DISABLE_FLASH_ATTN" -eq 1 ]; then
        echo "[install.sh] --no-flash-attn was specified; skipping flash-attn install."
        return 0
    fi
    if [ "$PLATFORM_FLASH_ATTN_INSTALL" -ne 1 ]; then
        echo "[install.sh] flash-attn is unsupported on platform=${PLATFORM}; skipping install."
        return 0
    fi

    local torch_ge_28
    if torch_ge_28=$(python - <<'EOF' 2>/dev/null
import re
import torch

version = torch.__version__.split("+", 1)[0]
match = re.match(r"^(\d+)\.(\d+)", version)
if match is None:
    print("0")
else:
    major, minor = (int(part) for part in match.groups())
    print("1" if (major, minor) >= (2, 8) else "0")
EOF
    ); then
        if [ "$torch_ge_28" = "1" ]; then
            flash_ver="2.8.3"
        fi
    fi

    local prebuilt_flash_versions=("$flash_ver")

    if [ "$PLATFORM_FLASH_ATTN_PREBUILT" -ne 1 ]; then
        echo "[install.sh] Building flash-attn==${flash_ver} from source on platform=${PLATFORM}..."
        uv pip uninstall flash-attn || true
        FLASH_ATTENTION_FORCE_BUILD=TRUE uv pip install "flash-attn==${flash_ver}" --no-build-isolation
        return 0
    fi
    # Detect Python tags
    local py_major py_minor
    py_major=$(python - <<'EOF'
import sys
print(sys.version_info.major)
EOF
)
    py_minor=$(python - <<'EOF'
import sys
print(sys.version_info.minor)
EOF
)
    local py_tag="cp${py_major}${py_minor}"   # e.g. cp311
    local abi_tag="${py_tag}"                 # we assume cpXY-cpXY ABI, adjust if needed

    # Detect torch version (major.minor) and strip dots, e.g. 2.6.0 -> 26
    local torch_mm
    torch_mm=$(python - <<'EOF'
import torch
v = torch.__version__.split("+")[0]
parts = v.split(".")
print(f"{parts[0]}.{parts[1]}")
EOF
)

    # Accelerator tag of the wheel: cu12 for CUDA 12.x, rocm7.2 for ROCm 7.2.
    local cu_tag
    if [ "$PLATFORM" = "amd" ]; then
        cu_tag="rocm${ROCM_VERSION}"
    else
        local cuda_mm cuda_major
        cuda_mm=$(detect_cuda_major_minor) || {
            echo "[install.sh] Could not detect CUDA version; falling back to source build." >&2
            FLASH_ATTENTION_FORCE_BUILD=TRUE uv pip install "flash-attn==${flash_ver}" --no-build-isolation
            return 0
        }
        cuda_major="${cuda_mm%% *}"
        cu_tag="cu${cuda_major}"
    fi
    local torch_tag="torch${torch_mm}"        # e.g. torch2.6

    # Match flash-attn wheel ABI to the currently installed torch build.
    local platform_tag="linux_x86_64"
    local cxx_abi
    cxx_abi=$(python - <<'EOF'
import torch

print("cxx11abiTRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "cxx11abiFALSE")
EOF
)

    uv pip uninstall flash-attn || true
    local prebuilt_ver base_url wheel_name flash_attn_release_hosts host
    flash_attn_release_hosts=(
        "https://github.com/Dao-AILab/flash-attention/releases/download"
        "https://github.com/RLinf/flash-attention/releases/download"
    )
    for prebuilt_ver in "${prebuilt_flash_versions[@]}"; do
        wheel_name="flash_attn-${prebuilt_ver}+${cu_tag}${torch_tag}${cxx_abi}-${py_tag}-${abi_tag}-${platform_tag}.whl"
        for host in "${flash_attn_release_hosts[@]}"; do
            base_url="${GITHUB_PREFIX}${host}/v${prebuilt_ver}"
            echo "[install.sh] Installing flash-attn prebuilt wheel ${wheel_name} from ${host}..."
            if uv pip install "${base_url}/${wheel_name}"; then
                return 0
            fi
            echo "[install.sh] flash-attn prebuilt wheel v${prebuilt_ver} was unavailable or failed to install from ${host}."
        done
    done
    echo "Flash attn installation via prebuilt wheels failed. Attempting to install from source..."
    FLASH_ATTENTION_FORCE_BUILD=TRUE uv pip install "flash-attn==${flash_ver}" --no-build-isolation
}

install_apex() {
    if [ "$DISABLE_APEX" -eq 1 ]; then
        echo "[install.sh] --no-apex was specified; skipping apex install."
        return 0
    fi
    if [ "$PLATFORM" != "nvidia" ]; then
        echo "[install.sh] Skipping apex install on platform=${PLATFORM} (CUDA-only)."
        return 0
    fi
    # Example URL: https://github.com/RLinf/apex/releases/download/25.09/apex-0.1+torch2.6-cp311-cp311-linux_x86_64.whl
    local base_url="${GITHUB_PREFIX}https://github.com/RLinf/apex/releases/download/25.09"

    local py_major py_minor
    py_major=$(python - <<'EOF'
import sys
print(sys.version_info.major)
EOF
)
    py_minor=$(python - <<'EOF'
import sys
print(sys.version_info.minor)
EOF
)

# Detect torch version (major.minor) and strip dots, e.g. 2.6.0 -> 26
    local torch_mm
    torch_mm=$(python - <<'EOF'
import torch
v = torch.__version__.split("+")[0]
parts = v.split(".")
print(f"{parts[0]}.{parts[1]}")
EOF
)
    local torch_tag="torch${torch_mm}"        # e.g. torch2.6
    local py_tag="cp${py_major}${py_minor}"   # e.g. cp311
    local abi_tag="${py_tag}"                 # we assume cpXY-cpXY ABI, adjust if needed
    local platform_tag="linux_x86_64"
    # Newer wheels embed the CUDA major (e.g. +cu13torch2.11); prefer that, then
    # fall back to the legacy torch-only name, then a source build.
    local torch_cu
    torch_cu=$(python - <<'EOF'
import torch
v = (torch.version.cuda or "").split(".")
print("cu" + v[0] if v and v[0] else "")
EOF
)
    local wheel_cu=""
    [ -n "$torch_cu" ] && wheel_cu="apex-0.1+${torch_cu}${torch_tag}-${py_tag}-${abi_tag}-${platform_tag}.whl"
    local wheel_legacy="apex-0.1+${torch_tag}-${py_tag}-${abi_tag}-${platform_tag}.whl"

    uv pip uninstall apex || true
    export NUM_THREADS=$(nproc)
    export NVCC_APPEND_FLAGS=${NVCC_APPEND_FLAGS:-"--threads ${NUM_THREADS}"}
    export APEX_PARALLEL_BUILD=${APEX_PARALLEL_BUILD:-${NUM_THREADS}}
    if [ -n "$wheel_cu" ] && uv pip install "${base_url}/${wheel_cu}"; then
        :
    elif uv pip install "${base_url}/${wheel_legacy}"; then
        :
    else
        echo "Apex installation via wheel failed. Attempting to install from source..."
        APEX_CPP_EXT=1 APEX_CUDA_EXT=1 uv pip install git+${GITHUB_PREFIX}https://github.com/RLinf/apex.git --no-build-isolation
    fi
}

install_natten() {
    if [ "$DISABLE_NATTEN" -eq 1 ]; then
        echo "[install.sh] --no-natten was specified; skipping natten install."
        return 0
    fi
    if [ "$PLATFORM" != "nvidia" ]; then
        echo "[install.sh] Skipping natten install on platform=${PLATFORM} (CUDA-only)."
        return 0
    fi

    # NATTEN ships no generic wheel — each release is tagged for a specific
    # torch x cuda x python combo. Build the wheel name from the installed
    # torch / cuda / python, like install_apex / install_flash_attn.
    # Example: natten-0.21.6+torch2110cu130-cp311-cp311-linux_x86_64.whl
    local py_major py_minor
    py_major=$(python - <<'EOF'
import sys
print(sys.version_info.major)
EOF
)
    py_minor=$(python - <<'EOF'
import sys
print(sys.version_info.minor)
EOF
)
    local py_tag="cp${py_major}${py_minor}"   # e.g. cp311
    local abi_tag="${py_tag}"                 # cpXY-cpXY ABI
    local platform_tag="linux_x86_64"
    local torch_full cu_full
    torch_full=$(python - <<'EOF'
import torch
print(torch.__version__.split("+")[0].replace(".", ""))
EOF
)
    local natten_version="0.21.6"
    if [ "${torch_full:-0}" -ge 2130 ] 2>/dev/null; then
        natten_version="0.21.7"
    fi
    cu_full=$(python - <<'EOF'
import torch
v = (torch.version.cuda or "").split(".")
print("".join(v[:2]))
EOF
)
    local torch_tag="torch${torch_full}"
    local cu_tag="cu${cu_full}"
    local natten_wheel="natten-${natten_version}+${torch_tag}${cu_tag}-${py_tag}-${abi_tag}-${platform_tag}.whl"
    local base_url="${GITHUB_PREFIX}https://github.com/SHI-Labs/NATTEN/releases/download/v${natten_version}"
    uv pip uninstall natten || true
    if uv pip install "${base_url}/${natten_wheel}"; then
        :
    else
        echo "[install.sh] WARNING: natten wheel ${natten_wheel} unavailable" \
             "(GITHUB_PREFIX=${GITHUB_PREFIX:-<none>}). Training will fail without it." \
             "Install manually from https://whl.natten.org." >&2
    fi
}

# Runs `git clone ARGS... URL TARGET_DIR`, retrying because GitHub mirrors such
# as gh-proxy.com intermittently reject clones. TARGET_DIR must be the last
# argument and must not exist; a partial checkout is removed between attempts.
git_clone_with_retry() {
    local target_dir="${!#}" attempt
    if [ -e "$target_dir" ]; then
        echo "[install.sh] ERROR: git clone target $target_dir already exists." >&2
        return 1
    fi
    for attempt in 1 2 3 4; do
        if git clone "$@"; then
            return 0
        fi
        rm -rf "$target_dir"
        echo "[install.sh] git clone into $target_dir failed (attempt ${attempt}/4)." >&2
        [ "$attempt" -lt 4 ] && sleep $(( attempt * 5 ))
    done
    echo "[install.sh] ERROR: git clone into $target_dir failed after 4 attempts." >&2
    return 1
}

clone_or_reuse_repo() {
    # Usage: clone_or_reuse_repo ENV_VAR_NAME DEFAULT_DIR GIT_URL [GIT_CLONE_ARGS...]
    # - If ENV_VAR_NAME is set, use it as the checkout location: reuse it when it
    #   already exists (no pull), otherwise clone GIT_URL into it. This lets a single
    #   path be shared across multiple venvs/models — clone once, reuse everywhere
    #   (e.g. set GR00T_PATH so every GR00T venv reuses one Isaac-GR00T clone).
    # - Otherwise, clone GIT_URL (with optional GIT_CLONE_ARGS) into DEFAULT_DIR if it doesn't exist.
    # If env var is not set and the directory already exists as a git repo, check if it is intact and re-clone it if not.
    # The resolved directory path is printed to stdout.
    local env_var_name="$1"
    local default_dir="$2"
    local git_url="$3"
    shift 3

    # Read the value of the environment variable safely under `set -u`.
    local env_value
    env_value="$(printenv "$env_var_name" 2>/dev/null || true)"

    local target_dir
    if [ -n "$env_value" ]; then
        target_dir="$env_value"
        if [ ! -d "$target_dir" ]; then
            echo "$env_var_name=$target_dir does not exist yet; cloning $git_url into it..." >&2
            git_clone_with_retry "$@" "$git_url" "$target_dir" >&2
        else
            echo "Reusing existing checkout at $env_var_name=$target_dir." >&2
            local want_ref="" prev="" arg current_ref
            for arg in "$@"; do
                [ "$prev" = "-b" ] && want_ref="$arg"
                prev="$arg"
            done
            if [ -n "$want_ref" ] && [ -d "$target_dir/.git" ]; then
                current_ref=$(git -C "$target_dir" rev-parse --abbrev-ref HEAD 2>/dev/null || true)
                if [ -n "$current_ref" ] && [ "$current_ref" != "$want_ref" ]; then
                    echo "[install.sh] WARNING: $env_var_name=$target_dir is on '${current_ref}', but this install asked for '${want_ref}'. Unset $env_var_name to have install.sh clone the right one." >&2
                fi
            fi
        fi
    else
        target_dir="$default_dir"
        if [ ! -d "$target_dir" ]; then
            git_clone_with_retry "$@" "$git_url" "$target_dir" >&2
        elif [ -d "$target_dir/.git" ]; then
            echo "Checking git repo $target_dir..." >&2
            local git_intact=1
            git -C "$target_dir" status --porcelain >/dev/null 2>&1 || git_intact=0
            if [ $git_intact -eq 1 ]; then
                echo "Git repo $target_dir is intact." >&2
            else
                echo "Git repo $target_dir is corrupted. Re-cloning..." >&2
                rm -rf "$target_dir"
                git_clone_with_retry "$@" "$git_url" "$target_dir" >&2
            fi
        fi
    fi

    printf '%s\n' "$(realpath "$target_dir")"
}

#=======================EMBODIED INSTALLERS=======================
assert_transformers_version() {
    local expected="$1"
    python - "$expected" <<'EOF'
from importlib.metadata import version
import sys

expected = sys.argv[1]
actual = version("transformers")
if actual != expected:
    raise SystemExit(f"Expected transformers=={expected}, found {actual}.")
EOF
}

install_qwen3_vl_sglang_deps() {
    local missing_tags=()
    [ -z "$TORCH_VERSION" ] && missing_tags+=("--torch 2.8.0")
    [ -z "$SGLANG_VERSION" ] && missing_tags+=("--sglang 0.5.4")
    [ -z "$TRANSFORMERS_VERSION" ] && missing_tags+=("--transformers 4.57.1")
    if [ ${#missing_tags[@]} -ne 0 ]; then
        echo "[install.sh] Qwen3-VL SGLang reward serving requires explicit install tags: ${missing_tags[*]}" >&2
        exit 1
    fi

    uv sync --extra agentic --inexact --active "${PLATFORM_UV_SYNC_ARGS[@]}" --no-install-project
    install_sglang "$SGLANG_VERSION"
    uv pip install "transformers==${TRANSFORMERS_VERSION}"
    python - "$TORCH_VERSION" "$SGLANG_VERSION" "$TRANSFORMERS_VERSION" <<'EOF'
from importlib.metadata import version
import sys

from packaging.version import Version
import sglang_router
import torch

expected_torch, expected_sglang, expected_transformers = sys.argv[1:4]
actual_torch = torch.__version__.split("+", 1)[0]
if actual_torch != expected_torch:
    raise SystemExit(f"Expected torch=={expected_torch}, found {torch.__version__}.")
actual_sglang = Version(version("sglang"))
expected_sglang_version = Version(expected_sglang)
if actual_sglang != expected_sglang_version:
    raise SystemExit(f"Expected sglang=={expected_sglang_version}, found {actual_sglang}.")
actual_transformers = version("transformers")
if actual_transformers != expected_transformers:
    raise SystemExit(
        f"Expected transformers=={expected_transformers}, found {actual_transformers}."
    )
version("sglang-router")
assert sglang_router is not None
EOF
}

install_common_embodied_deps() {
    local sync_args=()
    if [ "$MODEL" = "diffusion" ]; then
        sync_args+=(--inexact)
    fi
    uv sync --extra embodied --active "${sync_args[@]}" "${PLATFORM_UV_SYNC_ARGS[@]}" --no-install-project
    if [ -n "$PLATFORM_COMMON_REQ_EXCLUDE_RE" ]; then
        { grep -Ev "$PLATFORM_COMMON_REQ_EXCLUDE_RE" "$SCRIPT_DIR/embodied/envs/common.txt" || [ $? -eq 1 ]; } \
            | uv pip install -r -
    else
        uv pip install -r $SCRIPT_DIR/embodied/envs/common.txt
    fi
    if [ "$NO_ROOT" -eq 0 ]; then
        bash $SCRIPT_DIR/sys_deps.sh "$PLATFORM"
    fi
    if [ ${#PLATFORM_VENV_EXPORTS[@]} -gt 0 ]; then
        printf '%s\n' "${PLATFORM_VENV_EXPORTS[@]}" >> "$VENV_DIR/bin/activate"
    fi
}

is_aarch64_platform() {
    case "$(uname -m)" in
        aarch64|arm64)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

maybe_build_decord_from_source() {
    is_aarch64_platform || return 0

    local installed_version
    installed_version=$(python - <<'EOF'
try:
    import importlib.metadata as metadata
    print(metadata.version("decord"))
except Exception:
    pass
EOF
)
    if [ "$installed_version" = "0.6.0" ]; then
        echo "[install.sh] decord ${installed_version} already installed; skipping source build."
        return 0
    fi

    # The build needs cmake + a C/C++ toolchain from sys_deps.sh, which is
    # skipped under --no-root. Fail early with an actionable message instead of
    # a cryptic mid-build error.
    local tool
    for tool in cmake make cc; do
        if ! command -v "$tool" &>/dev/null; then
            echo "[install.sh] '$tool' not found, required to build decord from source on $(uname -m)." >&2
            echo "[install.sh] Install the build toolchain (run sys_deps.sh, i.e. drop --no-root) or set DECORD_PATH to a pre-built decord checkout." >&2
            return 1
        fi
    done

    echo "[install.sh] Building decord==0.6.0 from source on $(uname -m)..."
    local decord_path
    decord_path=$(clone_or_reuse_repo DECORD_PATH "$VENV_DIR/decord" https://github.com/dmlc/decord.git -b v0.6.0 --recurse-submodules)

    # decord's FindFFmpeg only locates the libraries when its own search picks
    # up the distribution's arch-specific paths. Pass what pkg-config reports,
    # which makes the finder accept them directly.
    local ffmpeg_args=() ffmpeg_inc ffmpeg_libdir ffmpeg_libs component
    if command -v pkg-config &>/dev/null && pkg-config --exists libavcodec libavformat; then
        ffmpeg_inc=$(pkg-config --variable=includedir libavcodec)
        ffmpeg_libdir=$(pkg-config --variable=libdir libavcodec)
        ffmpeg_libs=""
        for component in avformat avfilter avcodec avutil swresample avdevice; do
            [ -f "${ffmpeg_libdir}/lib${component}.so" ] && ffmpeg_libs="${ffmpeg_libs}${ffmpeg_libs:+;}${ffmpeg_libdir}/lib${component}.so"
        done
        if [ -n "$ffmpeg_libs" ] && [ -d "$ffmpeg_inc" ]; then
            ffmpeg_args=(-DFFMPEG_INCLUDE_DIR="$ffmpeg_inc" -DFFMPEG_LIBRARIES="$ffmpeg_libs")
        fi
    fi

    mkdir -p "$decord_path/build"
    (
        cd "$decord_path/build"
        cmake .. -DUSE_CUDA=0 -DCMAKE_BUILD_TYPE=Release "${ffmpeg_args[@]}"
        make -j"$(nproc)"
    )
    uv pip install "$decord_path/python" --no-build-isolation
}

sapien_aarch64_wheel_url() {
    local py_tag
    py_tag=$(python -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')
    printf '%s\n' "${GITHUB_PREFIX}https://github.com/haosulab/SAPIEN/releases/download/3.0.3/sapien-3.0.3-${py_tag}-${py_tag}-linux_aarch64.whl"
}

fix_sapien_aarch64_librt() {
    is_aarch64_platform || return 0
    # The aarch64 wheel bundles librt from glibc 2.28, which needs private
    # symbols from a libpthread of the same release and fails to load on
    # newer glibc. The system librt provides the same public symbols.
    local sapien_libs system_librt bundled_librt libdir
    sapien_libs=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("sapien").origin).parents[1] / "sapien.libs")')
    # Look the library up by path: ldconfig is statically linked and crashes
    # intermittently under QEMU user-mode emulation during arm64 cross-builds.
    system_librt=""
    for libdir in "/lib/$(uname -m)-linux-gnu" "/usr/lib/$(uname -m)-linux-gnu" /lib64 /usr/lib64; do
        if [ -e "$libdir/librt.so.1" ]; then
            system_librt="$libdir/librt.so.1"
            break
        fi
    done
    if [ -n "$system_librt" ]; then
        for bundled_librt in "$sapien_libs"/librt-*.so; do
            [ -f "$bundled_librt" ] && [ ! -L "$bundled_librt" ] && ln -sf "$system_librt" "$bundled_librt"
        done
    fi
}

maybe_build_mplib_from_source() {
    is_aarch64_platform || return 0

    local installed_version
    installed_version=$(python - <<'EOF'
try:
    import importlib.metadata as metadata
    print(metadata.version("mplib"))
except Exception:
    pass
EOF
)
    if [ -n "$installed_version" ]; then
        echo "[install.sh] mplib ${installed_version} already installed; skipping source build."
        return 0
    fi

    # PyPI ships no aarch64 wheel for mplib. Building Pinocchio + MPlib needs
    # C++ geometry/planning development libraries from the system package manager.
    local tool
    for tool in cmake c++ pkg-config; do
        if ! command -v "$tool" &>/dev/null; then
            echo "[install.sh] '$tool' not found, required to build mplib from source on $(uname -m)." >&2
            echo "[install.sh] Install the C++ build dependencies (on Debian/Ubuntu: libeigen3-dev libboost-system-dev libboost-filesystem-dev libboost-serialization-dev libompl-dev libfcl-dev libassimp-dev liborocos-kdl-dev liburdfdom-dev liboctomap-dev libccd-dev libtinyxml2-dev libconsole-bridge-dev libcppad-dev libclang-dev ninja-build pkg-config)." >&2
            return 1
        fi
    done
    local pkg
    for pkg in eigen3 fcl ompl urdfdom assimp; do
        if ! pkg-config --exists "$pkg" 2>/dev/null; then
            echo "[install.sh] Missing pkg-config package '$pkg', required to build mplib from source on $(uname -m)." >&2
            echo "[install.sh] On Debian/Ubuntu install: libeigen3-dev libboost-system-dev libboost-filesystem-dev libboost-serialization-dev libompl-dev libfcl-dev libassimp-dev liborocos-kdl-dev liburdfdom-dev liboctomap-dev libccd-dev libtinyxml2-dev libconsole-bridge-dev libcppad-dev libclang-dev ninja-build pkg-config" >&2
            return 1
        fi
    done

    echo "[install.sh] Building mplib==0.2.1 (with Pinocchio v2.6.21) from source on $(uname -m)..."
    local pinocchio_dir pinocchio_prefix pinocchio_build_dir mplib_dir mplib_build_src
    pinocchio_prefix="$(realpath "$VENV_DIR")/pinocchio-install"
    pinocchio_build_dir="$VENV_DIR/.pinocchio-build"
    mplib_build_src="$VENV_DIR/.mplib-build-src"
    pinocchio_dir=$(clone_or_reuse_repo PINOCCHIO_PATH "$VENV_DIR/pinocchio" https://github.com/stack-of-tasks/pinocchio.git -b v2.6.21 --depth 1 --recurse-submodules --shallow-submodules)
    if [ ! -f "$pinocchio_dir/cmake/base.cmake" ] && [ -d "$pinocchio_dir/.git" ]; then
        git -C "$pinocchio_dir" submodule update --init --recursive --depth 1
    fi
    mplib_dir=$(clone_or_reuse_repo MPLIB_PATH "$VENV_DIR/mplib" https://github.com/haosulab/MPlib.git -b v0.2.1 --depth 1 --recurse-submodules --shallow-submodules)
    if [ ! -f "$mplib_dir/third_party/pybind11/CMakeLists.txt" ] && [ -d "$mplib_dir/.git" ]; then
        git -C "$mplib_dir" submodule update --init --recursive --depth 1
    fi
    (
        trap 'rm -rf -- "$pinocchio_build_dir" "$mplib_build_src"' EXIT
        if [ ! -f "$pinocchio_prefix/lib/cmake/pinocchio/pinocchioConfig.cmake" ]; then
            generator_args=()
            command -v ninja &>/dev/null && generator_args=(-G Ninja)
            rm -rf -- "$pinocchio_build_dir"
            cmake -S "$pinocchio_dir" -B "$pinocchio_build_dir" "${generator_args[@]}" \
                -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_INSTALL_PREFIX="$pinocchio_prefix" \
                -DCMAKE_INSTALL_LIBDIR=lib \
                -DBUILD_TESTING=OFF \
                -DBUILD_PYTHON_INTERFACE=OFF \
                -DBUILD_WITH_AUTODIFF_SUPPORT=ON \
                -DBUILD_WITH_URDF_SUPPORT=ON
            cmake --build "$pinocchio_build_dir" -j"$(nproc)"
            cmake --install "$pinocchio_build_dir"
        fi

        # Stage a scratch copy so caller-supplied MPLIB_PATH stays clean and free of
        # venv-specific Pinocchio include paths.
        rm -rf -- "$mplib_build_src"
        cp -a "$mplib_dir" "$mplib_build_src"
        # Apply minimal aarch64 CMake adjustments in the scratch build tree:
        # extend Boost.MPL sequence limits for Pinocchio headers, drop -Werror for
        # newer GCC/Clang, and link the locally built Pinocchio C++ library.
        python - "$mplib_build_src/CMakeLists.txt" "$pinocchio_prefix" <<'PY'
import pathlib, sys
cmake_path = pathlib.Path(sys.argv[1])
prefix = sys.argv[2]
text = cmake_path.read_text()
mpl_def = "add_compile_definitions(BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS BOOST_MPL_LIMIT_LIST_SIZE=30 BOOST_MPL_LIMIT_VECTOR_SIZE=30)"
if mpl_def not in text:
    text = text.replace("set(CMAKE_CXX_STANDARD 17)", f"set(CMAKE_CXX_STANDARD 17)\n{mpl_def}", 1)
text = text.replace(" -Werror", "")
if "pinocchio::pinocchio" not in text:
    text = text.replace("set(LIBS ompl ", "set(LIBS pinocchio::pinocchio ompl ", 1)
if f"{prefix}/include" not in text:
    text = text.replace(
        "target_include_directories(mp PUBLIC ${OMPL_INCLUDE_DIRS} ${urdfdom_INCLUDE_DIRS})",
        f"target_include_directories(mp PUBLIC ${{OMPL_INCLUDE_DIRS}} ${{urdfdom_INCLUDE_DIRS}} {prefix}/include)",
        1,
    )
cmake_path.write_text(text)
PY

        uv pip install "libclang>=18" "setuptools-git-versioning" "pybind11" "cmake" "ninja" "toppra" "transforms3d"
        CMAKE_PREFIX_PATH="$pinocchio_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" \
        CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$pinocchio_prefix -DCMAKE_INSTALL_RPATH=$pinocchio_prefix/lib -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON" \
            uv pip install "$mplib_build_src" --no-build-isolation
    )

    if ! grep -q "pinocchio-install/lib" "$VENV_DIR/bin/activate" 2>/dev/null; then
        echo "export LD_LIBRARY_PATH=\"${pinocchio_prefix}/lib:\$LD_LIBRARY_PATH\"" >> "$VENV_DIR/bin/activate"
    fi
}

install_openvla_model() {
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            ;;
        frankasim)
            create_and_sync_venv
            install_common_embodied_deps
            install_frankasim_env
            ;;
        franka)
            create_and_sync_venv
            install_common_embodied_deps
            install_franka_franky_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for OpenVLA model." >&2
            exit 1
            ;;
    esac
    uv pip install git+${GITHUB_PREFIX}https://github.com/openvla/openvla.git --no-build-isolation
    install_flash_attn
    uv pip uninstall pynvml || true
}

install_openvla_oft_model() {
    case "$ENV_NAME" in
        franka)
            create_and_sync_venv
            install_common_embodied_deps
            install_franka_franky_env
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/RLinf/openvla-oft.git@RLinf/v0.1 --no-build-isolation
            ;;
        behavior)
            PYTHON_VERSION="3.10"
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git  --no-build-isolation
            install_behavior_env
            pushd ~ >/dev/null
            install_flash_attn
            popd >/dev/null
            ;;
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git  --no-build-isolation
            ;;
        metaworld)
            create_and_sync_venv
            install_common_embodied_deps
            install_flash_attn
            install_metaworld_env
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git  --no-build-isolation
            ;;
        calvin)
            create_and_sync_venv
            install_common_embodied_deps
            install_flash_attn
            install_calvin_env
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git  --no-build-isolation
            ;;
        robotwin)
            create_and_sync_venv
            install_common_embodied_deps
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/RLinf/openvla-oft.git@RLinf/v0.1  --no-build-isolation
            install_robotwin_env
            ;;
        opensora)
            create_and_sync_venv
            install_common_embodied_deps
            install_maniskill_libero_env
            install_opensora_world_model
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git
            ;;
        wan)
            create_and_sync_venv
            install_common_embodied_deps
            install_maniskill_libero_env
            install_wan_world_model
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git
            ;;
        liberopro)
            create_and_sync_venv
            install_common_embodied_deps
            install_liberopro_env
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git  --no-build-isolation
            ;;
        liberoplus)
            create_and_sync_venv
            install_common_embodied_deps
            install_liberoplus_env
            install_flash_attn
            uv pip install git+${GITHUB_PREFIX}https://github.com/moojink/openvla-oft.git  --no-build-isolation
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for OpenVLA-OFT model." >&2
            exit 1
            ;;
    esac
    uv pip uninstall pynvml || true
}

install_openpi_model() {
    case "$ENV_NAME" in
        arx5)
            if [ "$USER_SET_PYTHON" -eq 0 ]; then
                # The distributed ARX5 SDK contains CPython 3.12 extensions.
                PYTHON_VERSION="3.12"
            fi
            create_and_sync_venv
            install_common_embodied_deps
            install_arx5_env
            # Resolve OpenPI against the ARX5 SDK NumPy 1.x bound and match
            # transformers metadata to rlinf-transformer-openpi.
            uv pip install "rlinf-openpi==0.1.1" "transformers==4.53.2" \
                -r "$SCRIPT_DIR/embodied/envs/arx5.txt"
            use_opencv_gui_wheel
            ;;
        geniesim)
            create_and_sync_venv
            install_common_embodied_deps
            local index_args=()
            mapfile -t index_args < <(platform_index_args)
            # uv pip does not use uv sync's named sources. Keep OpenPI's
            # transitive Torch pins on the platform versions selected above.
            uv pip install "rlinf-openpi==0.1.1" "${index_args[@]}" \
                --overrides <(sed -nE 's/^[[:space:]]*"(torch(vision|audio)?==[^"]+)".*/\1/p' "$PYPROJECT_FILE")
            install_flash_attn
            install_geniesim_env
            ;;
        yam)
            create_and_sync_venv
            install_common_embodied_deps
            local yam_openpi_deps=(
                "numpy<2" "transformers==4.53.2" "gym-aloha==0.1.3"
                "mujoco==3.12.0" "dm-control==1.0.40"
            )
            (
                local i2rt_spec i2rt_repo i2rt_build
                i2rt_spec=$(sed -n 's/^i2rt @ git+//p' "$SCRIPT_DIR/embodied/envs/yam.txt")
                i2rt_repo=$(clone_or_reuse_repo I2RT_PATH "$VENV_DIR/i2rt" "${i2rt_spec%@*}")
                i2rt_build=$(mktemp -d)
                trap 'rm -rf -- "$i2rt_build"' EXIT
                git -C "$i2rt_repo" archive "${i2rt_spec##*@}" | tar -x -C "$i2rt_build"
                # TODO(guozhen): relax these pinned OpenPI dependencies once rlinf-openpi-lite is adopted.
                # OpenPI needs NumPy 1; Rerun is only used by SDK visualization examples.
                python - "$i2rt_build" <<'EOF'
from pathlib import Path
import sys

root = Path(sys.argv[1])
project = root / "pyproject.toml"
text = project.read_text()
text = text.replace('"numpy==2.2.6"', '"numpy>=1.26.4,<=2.2.6"')
text = text.replace('    "rerun-sdk>=0.32.2",\n', '')
text = text.replace(
    "[project.optional-dependencies]\n",
    '[project.optional-dependencies]\nvisualization = ["rerun-sdk>=0.32.2"]\n',
)
project.write_text(text)
(root / "override.txt").write_text(f"i2rt @ {root.as_uri()}\n")
EOF
                install_yam_env --override "$i2rt_build/override.txt" "${yam_openpi_deps[@]}"
            )
            uv pip install "rlinf-openpi==0.1.1" "${yam_openpi_deps[@]}"
            install_flash_attn
            ;;
        behavior)
            PYTHON_VERSION="3.10"
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_behavior_env
            uv pip install "${RAY_COMPAT_DEPS[@]}"
            pushd ~ >/dev/null
            install_flash_attn
            popd >/dev/null
            ;;
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            ;;
        metaworld)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            install_metaworld_env
            ;;
        calvin)
            create_and_sync_venv
            install_common_embodied_deps
            install_flash_attn
            install_calvin_env
            # Stock transformers and rlinf-transformer-openpi share the
            # transformers/ dir but are different packages; uninstall first so
            # 4.57/5.x leftovers are not scanned as mistral-common backends.
            uv pip uninstall -y transformers || true
            uv pip install "rlinf-openpi==0.1.1"
            ;;
        robocasa)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            install_robocasa_env
            ;;
        robocasa365)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install git+${GITHUB_PREFIX}https://github.com/RLinf/openpi
            install_flash_attn
            install_robocasa365_env
            ;;
        rmbench)
            create_and_sync_venv
            install_common_embodied_deps
            install_lerobot "rlinf-openpi==0.1.1" h5py
            install_flash_attn
            echo "[install.sh] Installed OpenPI training/data/inference dependencies for RMBench."
            echo "[install.sh] Install the RMBench SAPIEN/CuRobo simulator separately (requires torch 2.6.0): rlinf install embodied --env rmbench --venv .rmbench-venv"
            ;;
        robotwin)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            install_robotwin_env
            ;;
        robodojo)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            # Keep the RoboDojo pins and the self-check last: OpenPI declares
            # torch==2.7.1 and its own lerobot/opencv bounds.
            install_robodojo_env
            ;;
        isaaclab)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_isaaclab_env
            # Torch is modified in Isaac Lab, install flash-attn afterwards
            install_flash_attn
            uv pip install numpydantic==1.7.0 pydantic==2.11.7 numpy==1.26.0
            ;;
        roboverse)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            install_roboverse_env
            ;;
        franka)
            create_and_sync_venv
            install_common_embodied_deps
            install_franka_franky_env
            uv pip install "rlinf-openpi==0.1.1"
            install_flash_attn
            ;;
        so101)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install "rlinf-openpi==0.1.1"
            install_so101_env
            install_flash_attn
            ;;
        ur5e)
            create_and_sync_venv
            install_common_embodied_deps
            install_ur5e_env
            uv pip install "rlinf-openpi==0.1.1"
            use_opencv_gui_wheel
            install_flash_attn
            ;;
        polaris)
            create_and_sync_venv
            install_common_embodied_deps
            install_polaris_env
            uv pip install "rlinf-openpi==0.1.1"
            ;;
        dexjoco)
            create_and_sync_venv
            install_common_embodied_deps
            install_dexjoco_env
            install_dexjoco_lerobot "rlinf-openpi==0.1.1" "dm-control==1.0.36"
            install_flash_attn
            ;;
        robolab)
            create_and_sync_venv
            install_common_embodied_deps
            install_robolab_env
            uv pip uninstall transformers || true
            uv pip install "rlinf-openpi==0.1.1"
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for OpenPI model." >&2
            exit 1
            ;;
    esac

    # Enforce RLinf-compatible runtime pins to avoid known breakages.
    # openpi/orbax require jax.experimental.layout.DeviceLocalLayout (removed in jax>=0.7.0).
    uv pip install -r "$SCRIPT_DIR/embodied/models/openpi.txt"
    if [ "$PLATFORM" = "ascend" ]; then
        uv pip install -r "$SCRIPT_DIR/embodied/models/ascend/openpi.txt"
    fi

    # Replace transformers models with OpenPI's modified versions
    local py_major_minor
    py_major_minor=$(python - <<'EOF'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
EOF
)
    cp -r --remove-destination "$VENV_DIR/lib/python${py_major_minor}/site-packages/openpi/models_pytorch/transformers_replace/"* \
        "$VENV_DIR/lib/python${py_major_minor}/site-packages/transformers/"
    
    bash $SCRIPT_DIR/embodied/download_assets.sh --assets openpi
    # rlinf-openpi pulls rlinf-transformer-openpi (a transformers 4.53 fork) into
    # the same package dir as the stock transformers, so two distributions claim
    # `transformers` with conflicting tokenizers bounds. The fork's files win at
    # runtime, so re-assert its bound; otherwise a later resolve drifts tokenizers
    # past 0.22 and transformers refuses to import.
    uv pip install "tokenizers>=0.21,<0.22"
    uv pip uninstall pynvml || true
}

install_phyai_runtime() {
    local phyai_version="0.2.0rc1"
    local cuda_line expected_cuda_major cudart_lib
    cuda_line=$(agentic_cuda_line)
    case "$cuda_line" in
        cu12)
            expected_cuda_major=12
            cudart_lib=libcudart.so.12
            ;;
        cu13)
            expected_cuda_major=13
            cudart_lib=libcudart.so.13
            ;;
        *)
            echo "[install.sh] ERROR: unsupported PhyAI CUDA line: ${cuda_line}." >&2
            exit 1
            ;;
    esac
    local torch_before transformers_before version_output
    version_output=$(python - "$cuda_line" "$expected_cuda_major" <<'PYEOF'
import sys

import torch
import transformers

expected_line, expected_major = sys.argv[1:]
torch_cuda = torch.version.cuda
actual_major = torch_cuda.split(".", 1)[0] if torch_cuda else None
if actual_major != expected_major:
    raise SystemExit(
        "PhyAI CUDA line mismatch: "
        f"expected {expected_line}, but torch.version.cuda={torch_cuda!r}."
    )
print(torch.__version__, transformers.__version__)
PYEOF
) || exit 1
    read -r torch_before transformers_before <<< "$version_output"

    install_engine_requirements "$(agentic_requirements_file phyai "$phyai_version")"
    env -u UV_TORCH_BACKEND uv pip install --no-deps \
        "phyai==${phyai_version}" \
        "phyai-kernel==${phyai_version}" \
        "phyai-ext==${phyai_version}" \
        --index https://mingti-org.github.io/phyai/simple/
    install_engine_requirements "$SCRIPT_DIR/agentic/phyai_${phyai_version}_http.txt"
    env -u UV_TORCH_BACKEND uv pip install --no-deps \
        "phyai-gateway==${phyai_version}" \
        "phyai-utils-tools==${phyai_version}" \
        --index https://mingti-org.github.io/phyai/simple/

    export CUDNN_FRONTEND_CUDART_LIB_NAME="$cudart_lib"
    if grep -q '^export CUDNN_FRONTEND_CUDART_LIB_NAME=' "$VENV_DIR/bin/activate" 2>/dev/null; then
        sed -i "s|^export CUDNN_FRONTEND_CUDART_LIB_NAME=.*|export CUDNN_FRONTEND_CUDART_LIB_NAME=${cudart_lib}|" "$VENV_DIR/bin/activate"
    else
        echo "export CUDNN_FRONTEND_CUDART_LIB_NAME=${cudart_lib}" >> "$VENV_DIR/bin/activate"
    fi

    python - "$torch_before" "$transformers_before" <<'PYEOF'
import sys
from importlib.metadata import version

import phyai_gateway
import phyai_utils_tools
import torch
import transformers
from phyai.engine import Engine, EngineArgs
from phyai.models.pi05.main_pi05 import PI05Args
from phyai.models.pi05.scheduler_pi05 import PI05Request, PI05RolloutRequest

expected_torch, expected_transformers = sys.argv[1:]
if torch.__version__ != expected_torch:
    raise SystemExit(
        f"PhyAI installation changed Torch: {expected_torch} -> {torch.__version__}."
    )
if transformers.__version__ != expected_transformers:
    raise SystemExit(
        "PhyAI installation changed Transformers: "
        f"{expected_transformers} -> {transformers.__version__}."
    )
assert all((Engine, EngineArgs, PI05Args, PI05Request, PI05RolloutRequest))
assert phyai_gateway.__name__ == "phyai_gateway"
assert phyai_utils_tools.__name__ == "phyai_utils_tools"
print(
    "[install.sh] PhyAI import smoke passed; "
    f"phyai={version('phyai')}, phyai-kernel={version('phyai-kernel')}, "
    f"phyai-ext={version('phyai-ext')}, "
    f"phyai-gateway={version('phyai-gateway')}, "
    f"phyai-utils-tools={version('phyai-utils-tools')}, "
    f"torch={torch.__version__}, transformers={transformers.__version__}."
)
PYEOF
}

install_psi0_model() {
    case "$ENV_NAME" in
        simple)
            PYTHON_VERSION="3.10"
            create_and_sync_venv
            install_common_embodied_deps
            install_simple_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Psi0 model." >&2
            exit 1
            ;;
    esac

    local psi0_dir
    psi0_dir=$(clone_or_reuse_repo PSI0_PATH "$VENV_DIR/Psi0" https://github.com/physical-superintelligence-lab/Psi0.git)
    if [ -z "${PSI0_PATH:-}" ]; then
        git -C "$psi0_dir" checkout a32e57a3fabb8590c80677f9cd3d1fc3db60eb06 >&2
    fi
    uv pip install -r "$SCRIPT_DIR/embodied/models/psi0.txt"
    uv pip install -e "$psi0_dir" --no-deps
    install_flash_attn
}

install_pi0_fast_model() {
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            uv pip install -r "$SCRIPT_DIR/embodied/models/pi0_fast.txt"
            install_hf_libero_env
            if [ "$ENV_NAME" = "maniskill_libero" ]; then
                install_maniskill_libero_extras
            fi
            python - <<'EOF'
import importlib
import sys

import torch
import transformers

module = importlib.import_module("lerobot.policies.pi0_fast")
missing = [
    name for name in ("PI0FastPolicy", "PI0FastConfig") if not hasattr(module, name)
]
if missing:
    raise RuntimeError(f"LeRobot pi0_fast API missing: {missing}")
if sys.version_info < (3, 12):
    raise RuntimeError(
        f"pi0_fast requires Python >=3.12, got {sys.version.split()[0]}"
    )
print(
    "[install.sh] pi0_fast smoke: "
    f"python={sys.version.split()[0]}, torch={torch.__version__}, "
    f"transformers={transformers.__version__}"
)
EOF
            install_flash_attn
            uv pip uninstall pynvml || true
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for pi0_fast model." >&2
            exit 1
            ;;
    esac
}

install_molmoact2_model() {
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for MolmoAct2 model." >&2
            exit 1
            ;;
    esac

    # RLinf's LeRobot fork carries the MolmoAct2 inference branch on top of
    # huggingface/lerobot, with the Python 3.11 backports and the NumPy 1.x /
    # transformers pins the LIBERO stack needs (branch RLinf/molmoact2-hf-inference).
    local molmoact2_lerobot_path
    molmoact2_lerobot_path=$(clone_or_reuse_repo MOLMOACT2_LEROBOT_PATH "$VENV_DIR/lerobot" https://github.com/RLinf/lerobot.git -b "${MOLMOACT2_LEROBOT_REF:-RLinf/molmoact2-hf-inference}" --depth 1)

    uv pip install "$molmoact2_lerobot_path"

    uv pip uninstall pynvml || true
}

install_starvla_model() {
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for StarVLA model." >&2
            exit 1
            ;;
    esac

    local starvla_path
    starvla_path=$(clone_or_reuse_repo STARVLA_PATH "$VENV_DIR/starVLA" https://github.com/starVLA/starVLA.git -b "${STARVLA_GIT_REF:-starVLA-v1.6}" --depth 1)

    # Prefer upstream StarVLA requirements first when available.
    if [ -f "$starvla_path/requirements.txt" ]; then
        maybe_build_decord_from_source
        # eva-decord ships the same `decord` module as decord and has no
        # aarch64 wheel, so install decord alone.
        grep -Ev '^[[:space:]]*eva-decord' "$starvla_path/requirements.txt" \
            | uv pip install -r -
    fi

    # Enforce RLinf-compatible runtime pins to avoid known breakages.
    uv pip install -r "$SCRIPT_DIR/embodied/models/starvla.txt"
    uv pip install -e "$starvla_path" --no-deps

    # Some StarVLA revisions call logger.log() on an overwatch logger that only
    # provides warning/info/error. Keep this patch guarded and optional.
    local framework_init="$starvla_path/starVLA/model/framework/__init__.py"
    if [ "${STARVLA_SKIP_LOGGER_PATCH:-0}" != "1" ] && [ -f "$framework_init" ]; then
        if grep "logger\\.log\\(" "$framework_init" >/dev/null 2>&1; then
            sed -i 's/logger\.log(/logger.warning(/g' "$framework_init"
        fi
    fi

    install_flash_attn
    install_ascend_tensorflow_pins
    uv pip uninstall pynvml || true
}

install_evo1_model() {
    # Evo-1 = InternVL3-1B + flow-matching action head (branch: evo1-flash).
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Evo-1 model." >&2
            exit 1
            ;;
    esac

    local evo1_path
    evo1_path=$(clone_or_reuse_repo EVO1_PATH "$VENV_DIR/Evo-1" https://github.com/RLinf/Evo-1.git -b "${EVO1_GIT_REF:-evo1-flash}" --depth 1)

    uv pip install -r "$SCRIPT_DIR/embodied/models/evo1.txt"

    # The RLinf fork carries packaging metadata, so 'import scripts.Evo1' and
    # 'import config' resolve from a normal install. Editable, because Evo-1
    # resolves its dataset cache relative to __file__.
    uv pip install -e "$evo1_path"

    install_flash_attn
    uv pip uninstall pynvml || true
}

install_gr00t_model() {
    create_and_sync_venv
    install_common_embodied_deps

    local gr00t_path
    gr00t_path=$(clone_or_reuse_repo GR00T_PATH "$VENV_DIR/gr00t" https://github.com/NVIDIA/Isaac-GR00T.git -b n1.5-release)
    uv pip install -e "$gr00t_path" --no-deps
    maybe_build_decord_from_source
    uv pip install -r "$SCRIPT_DIR/embodied/models/gr00t.txt"
    case "$ENV_NAME" in
        franka)
            install_franka_franky_env
            install_flash_attn
            ;;
        maniskill_libero|libero)
            install_${ENV_NAME}_env
            install_flash_attn
            uv pip install -r "$SCRIPT_DIR/embodied/models/gr00t.txt"
            ;;
        isaaclab)
            install_isaaclab_env
            # Torch is modified in Isaac Lab, install flash-attn afterwards
            install_flash_attn
            uv pip install numpydantic==1.7.0 pydantic==2.11.7 numpy==1.26.0
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Gr00t model." >&2
            exit 1
            ;;
    esac
    install_ascend_tensorflow_pins
    uv pip uninstall pynvml || true
}

install_gr00t_n1d6_model() {
    create_and_sync_venv
    install_common_embodied_deps

    local gr00t_path
    gr00t_path=$(clone_or_reuse_repo GR00T_PATH "$VENV_DIR/gr00t" "https://github.com/RLinf/Isaac-GR00T.git" -b n1.6.1-release)
    uv pip install -e "$gr00t_path" --no-deps

    case "$ENV_NAME" in
        maniskill_libero)
            install_maniskill_libero_env
            install_flash_attn
            ;;
        *)
            echo "Environment '$ENV_NAME' is not yet validated for Gr00t 1.6." >&2
            exit 1
            ;;
    esac

    # Environment installs may resolve a different Transformers version;
    # apply the Eagle3-compatible model pins last.
    uv pip install -r "$SCRIPT_DIR/embodied/models/gr00t_n1d6.txt"

    uv pip uninstall pynvml || true
}

install_gr00t_n1d7_model() {
    create_and_sync_venv
    install_common_embodied_deps

    local gr00t_path
    gr00t_path=$(clone_or_reuse_repo GR00T_PATH "$VENV_DIR/gr00t" "https://github.com/NVIDIA/Isaac-GR00T.git" -b n1.7-release)
    uv pip install -e "$gr00t_path" --no-deps

    case "$ENV_NAME" in
        maniskill_libero)
            install_maniskill_libero_env
            install_flash_attn
            ;;
        *)
            echo "Environment '$ENV_NAME' is not yet validated for Gr00t N1.7." >&2
            exit 1
            ;;
    esac

    # Apply the backbone's version pins after environment dependency resolution.
    uv pip install -r "$SCRIPT_DIR/embodied/models/gr00t_n1d7.txt"

    uv pip uninstall pynvml || true
}

install_dexbotic_model() {
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps

            local dexbotic_path
            dexbotic_path=$(clone_or_reuse_repo DEXBOTIC_PATH "$VENV_DIR/dexbotic" https://github.com/dexmal/dexbotic.git -b 0.2.0)
            maybe_build_decord_from_source
            uv pip install -e "$dexbotic_path" "transformers==4.53.2"

            install_${ENV_NAME}_env
            uv pip install transformers==4.53.2
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Dexbotic model." >&2
            exit 1
            ;;
    esac
    uv pip uninstall pynvml || true
}

install_lingbot_vla_model() {
    create_and_sync_venv
    install_common_embodied_deps
    local lingbotvla_dir
    lingbotvla_dir=$(clone_or_reuse_repo LINGBOT_PATH "$VENV_DIR/lingbot-vla" ${GITHUB_PREFIX}https://github.com/RLinf/lingbot-vla.git --recurse-submodules)
    uv pip install -e $lingbotvla_dir
    uv pip install -r $lingbotvla_dir/requirements.txt
    uv pip install -e $lingbotvla_dir/lingbotvla/models/vla/vision_models/lingbot-depth/ --no-deps
    uv pip install -e $lingbotvla_dir/lingbotvla/models/vla/vision_models/MoGe --no-deps

    install_lerobot
    local index_args=()
    mapfile -t index_args < <(platform_index_args)
    env -u UV_TORCH_BACKEND uv pip install "${index_args[@]}" \
        -r $SCRIPT_DIR/embodied/models/lingbotvla.txt

    case "$ENV_NAME" in
        robotwin)
            install_robotwin_env
            install_flash_attn
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Lingbot-VLA model." >&2
            exit 1
            ;;
    esac
    uv pip uninstall pynvml || true
}

install_lingbot_vla_v2_model() {
    create_and_sync_venv
    install_common_embodied_deps
    # The RLinf fork's rlinf branch adds the checkpoint metadata and PPO MoE hooks.
    local vla2_path
    vla2_path=$(clone_or_reuse_repo LINGBOT_VLA_V2_PATH "$VENV_DIR/lingbot-vla-v2" "${GITHUB_PREFIX}https://github.com/RLinf/lingbot-vla-v2.git" -b rlinf)
    uv pip install -e "$vla2_path" --no-deps

    case "$ENV_NAME" in
        robotwin)
            install_robotwin_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for LingBot-VLA V2." >&2
            exit 1
            ;;
    esac
    # Depth teacher (MoGe-2) dependency for LingBot-VLA V2 SFT.
    uv pip install "utils3d @ git+${GITHUB_PREFIX}https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"
    # Model pins go last so the env install cannot move them.
    uv pip install -r "$SCRIPT_DIR/embodied/models/lingbotvlav2.txt"
    # Keep the training stack while installing the LeRobot v3 dataset API.
    uv pip install --no-config --no-deps "datasets==4.1.1" "lerobot==0.4.4"
    install_flash_attn
}

install_abot_m0_model() {
    create_and_sync_venv
    install_common_embodied_deps

    local abot_path
    local vggt_path
    abot_path=$(clone_or_reuse_repo ABOT_PATH "$VENV_DIR/abot" https://github.com/RLinf/ABot-Manipulation.git)
    vggt_path=$(clone_or_reuse_repo VGGT_PATH "$VENV_DIR/vggt" https://github.com/RLinf/vggt.git)

    uv pip install -e "$vggt_path"

    uv pip install -e "$abot_path" --no-deps

    maybe_build_decord_from_source
    uv pip install -r $SCRIPT_DIR/embodied/models/abot.txt

    install_flash_attn

    case "$ENV_NAME" in
        maniskill_libero)
            install_maniskill_libero_env
            ;;
        robocasa)
            install_robocasa_env
            ;;
        robotwin)
            install_robotwin_env
            ;;
        liberoplus)
            install_liberoplus_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for ABot-M0 model." >&2
            exit 1
            ;;
    esac

    # Keep ABot-M0 runtime PEFT on the expected version after all installs.
    uv pip install peft==0.18.1

    uv pip uninstall pynvml || true
}

install_dreamzero_deps() {
    local dreamzero_path
    dreamzero_path=$(clone_or_reuse_repo DREAMZERO_PATH "$VENV_DIR/dreamzero" https://github.com/dreamzero0/dreamzero.git)
    if [ -z "${DREAMZERO_PATH:-}" ]; then
        git -C "$dreamzero_path" checkout "${DREAMZERO_GIT_REF:-ab790c198fbce33503358efbbd4187ce9a89adf3}" >&2
    fi

    maybe_build_decord_from_source
    uv pip install -r "$SCRIPT_DIR/embodied/models/dreamzero.txt"
    python -m pip install -e "$dreamzero_path" --no-deps --ignore-requires-python
}

install_dreamzero_model() {
    case "$ENV_NAME" in
        behavior)
            # BEHAVIOR/OmniGibson currently requires Python 3.10 and installs
            # its own Torch 2.5.1 stack inside install_behavior_env.
            PYTHON_VERSION="3.10"
            create_and_sync_venv
            install_common_embodied_deps
            install_behavior_env
            install_dreamzero_deps
            pushd ~ >/dev/null
            install_flash_attn
            popd >/dev/null
            ;;
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            install_dreamzero_deps
            install_flash_attn
            ;;
        "")
            create_and_sync_venv
            install_common_embodied_deps
            install_dreamzero_deps
            install_flash_attn
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for DreamZero model." >&2
            exit 1
            ;;
    esac
}

install_paddle_gpu() {
    local paddle_gpu_ver=""
    local paddle_gpu_index=""
    local paddle_gpu_index_cuda12="https://www.paddlepaddle.org.cn/packages/stable/cu120/paddlepaddle-gpu/"
    local paddle_gpu_index_cuda11="https://www.paddlepaddle.org.cn/packages/stable/cu118/paddlepaddle-gpu/"

    local cuda_mm cuda_major
    if cuda_mm=$(detect_cuda_major_minor) 2>/dev/null; then
        cuda_major="${cuda_mm%% *}"
    else
        cuda_major=""
    fi

    if [ "$cuda_major" = "12" ]; then
        paddle_gpu_ver="2.6.2.post120"
        paddle_gpu_index="$paddle_gpu_index_cuda12"
    elif [ "$cuda_major" = "11" ]; then
        paddle_gpu_ver="2.6.2"
        paddle_gpu_index="$paddle_gpu_index_cuda11"
    else
        echo "[install.sh] --paddle-gpu supports only CUDA 11.x and 12.x; detected CUDA ${cuda_major:-<none>}." >&2
        return 1
    fi

    if PADDLE_GPU_VERSION="$paddle_gpu_ver" python - <<'EOF'
import os
from importlib.metadata import PackageNotFoundError, version

try:
    gpu_version = version("paddlepaddle-gpu")
    version("paddlepaddle")
except PackageNotFoundError as error:
    if error.name == "paddlepaddle":
        import paddle

        if gpu_version == os.environ["PADDLE_GPU_VERSION"] and paddle.device.is_compiled_with_cuda():
            raise SystemExit(0)
raise SystemExit(1)
EOF
    then
        echo "[install.sh] paddlepaddle-gpu==${paddle_gpu_ver} is already installed; skipping."
        return 0
    fi

    uv pip uninstall paddlepaddle paddlepaddle-gpu 2>/dev/null || true
    echo "[install.sh] Installing paddlepaddle-gpu==${paddle_gpu_ver} for CUDA ${cuda_major}.x"
    # The exact CUDA 12 build only exists on PaddlePaddle's index. Dependencies
    # continue to use UV_DEFAULT_INDEX, including the --use-mirror setting.
    uv pip install --find-links "$paddle_gpu_index" \
        "paddlepaddle-gpu==${paddle_gpu_ver}"
    if ! python -c 'import paddle; raise SystemExit(not paddle.device.is_compiled_with_cuda())'; then
        uv pip uninstall paddlepaddle-gpu 2>/dev/null || true
        echo "[install.sh] Installed PaddlePaddle package is not CUDA-enabled." >&2
        return 1
    fi
}

install_fastwam_deps() {
    local fastwam_path
    local fastwam_ref="${FASTWAM_GIT_REF:-45d8e1458921d83f8ad6cf9ce993d371208dabd0}"
    local use_external_fastwam=0
    if [ -n "${FASTWAM_PATH:-}" ]; then
        use_external_fastwam=1
    fi

    # Fetch the upstream repository only when the checkout is missing and pin
    # the adapter to a reproducible detached commit.
    fastwam_path=$(clone_or_reuse_repo FASTWAM_PATH "$VENV_DIR/FastWAM" \
        https://github.com/yuantianyuan01/FastWAM.git --filter=blob:none --no-checkout)
    if [ "$use_external_fastwam" -eq 0 ] || [ ! -f "$fastwam_path/pyproject.toml" ]; then
        if ! git -C "$fastwam_path" cat-file -e "$fastwam_ref^{commit}" 2>/dev/null; then
            git -C "$fastwam_path" fetch --depth 1 origin "$fastwam_ref" >&2
        fi
        git -C "$fastwam_path" checkout --detach "$fastwam_ref" >&2
    fi
    if [ ! -f "$fastwam_path/pyproject.toml" ]; then
        echo "FastWAM checkout is missing pyproject.toml: $fastwam_path" >&2
        exit 1
    fi

    # RLinf selects the platform-specific Torch stack. Install the remaining
    # pinned runtime dependencies without re-resolving upstream Torch pins.
    uv pip install -r "$SCRIPT_DIR/embodied/models/fastwam.txt"
    uv pip install -e "$fastwam_path" --no-deps
}

install_fastwam_model() {
    create_and_sync_venv
    install_common_embodied_deps

    case "$ENV_NAME" in
        libero)
            install_libero_env
            ;;
        liberoplus)
            install_liberoplus_env
            ;;
        "")
            # Environment-free installation supports offline FastWAM SFT.
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for FastWAM model." >&2
            exit 1
            ;;
    esac

    install_fastwam_deps

    # robosuite 1.4.1 uses the pre-3.10 mj_fullM calling convention. Scope the
    # known-good version to FastWAM so ordinary LIBERO installs are unchanged.
    uv pip install "mujoco==3.3.7"
}

install_cosmos3_deps() {
    local cosmos_path
    # Skip Git LFS demo media (assets/, *.mp4, *.png); training only uses Python code and JSON stats.
    cosmos_path=$(GIT_LFS_SKIP_SMUDGE=1 clone_or_reuse_repo COSMOS_FRAMEWORK_PATH "$VENV_DIR/cosmos-framework" "${GITHUB_PREFIX}https://github.com/NVIDIA/cosmos-framework.git")
    if [ -z "${COSMOS_FRAMEWORK_PATH:-}" ]; then
        # Revision the Cosmos3 Nano and Edge examples are validated with.
        GIT_LFS_SKIP_SMUDGE=1 git -C "$cosmos_path" checkout "${COSMOS3_GIT_REF:-09f23119ea92c707207bba55565e7a09d16896a2}" >&2
    fi

    if [ "$ENGINE" = "sglang" ]; then
        # lerobot==0.3.3 caps torch<2.8.0 in metadata; install it --no-deps
        # alongside its non-torch runtime deps so the SGLang torch stack stays intact.
        sed '/^lerobot==/d' "$SCRIPT_DIR/embodied/models/cosmos3.txt" \
            | uv pip install -r -
        uv pip install "datasets<=3.6.0,>=2.19.0" "draccus==0.10.0" "jsonlines>=4.0.0" "deepdiff<9.0.0,>=7.0.1"
        uv pip install --no-deps "lerobot==0.3.3"
    else
        uv pip install -r "$SCRIPT_DIR/embodied/models/cosmos3.txt"
    fi
    python -m pip install -e "$cosmos_path" --no-deps --ignore-requires-python

    # Cosmos3 targets Python 3.12; on 3.11 `from typing import override` fails
    # (override is 3.12+) and cosmos_framework won't import (convert_model_to_dcp,
    # SFT, eval all hit it). Backfill typing.override site-wide via sitecustomize.py
    # so any python invocation in this venv imports cleanly -- no manual PYTHONPATH.
    local _sp
    _sp=$(python -c 'import site;print(site.getsitepackages()[0])' 2>/dev/null || true)
    if [ -n "$_sp" ] && [ ! -f "$_sp/sitecustomize.py" ]; then
        cat > "$_sp/sitecustomize.py" <<'PYEOF'
# Backfill Python 3.12 typing names on 3.11 so cosmos_framework (which targets
# the 3.12 docker image) imports cleanly. `override` is a no-op decorator.
import typing as _t
if not hasattr(_t, "override"):
    try:
        from typing_extensions import override as _override
        _t.override = _override
    except Exception:
        pass
PYEOF
        echo "[install.sh] Wrote py3.11 typing.override backfill to $_sp/sitecustomize.py" >&2
    fi

    install_natten
}

install_cosmos3_model() {
    case "$ENV_NAME" in
        maniskill_libero|libero)
            create_and_sync_venv
            install_common_embodied_deps
            install_${ENV_NAME}_env
            install_cosmos3_deps
            ;;
        "")
            create_and_sync_venv
            install_common_embodied_deps
            install_cosmos3_deps
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Cosmos3 model." >&2
            exit 1
            ;;
    esac
    if [ "$ENGINE" != "sglang" ]; then
        install_flash_attn
    fi
}

install_openwam_deps() {
    local openwam_path
    openwam_path=$(clone_or_reuse_repo OPENWAM_PATH "$VENV_DIR/openwam" "${GITHUB_PREFIX}https://github.com/OpenWAM-Official/OpenWAM.git")
    if [ -z "${OPENWAM_PATH:-}" ]; then
        git -C "$openwam_path" checkout "${OPENWAM_GIT_REF:-a8992b613fdb5b1c4649f53b3a914379c49e3892}" >&2
    fi

    uv pip install -r "$SCRIPT_DIR/embodied/models/openwam.txt"
    # --no-deps: OpenWAM pins transformers>=5.5 and deepspeed<0.19, neither of which
    # it actually needs. See embodied/models/openwam.txt for the analysis.
    uv pip install -e "$openwam_path" --no-deps
}

install_openwam_model() {
    create_and_sync_venv
    install_common_embodied_deps

    case "$ENV_NAME" in
        maniskill_libero|libero)
            install_${ENV_NAME}_env
            ;;
        "")
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for OpenWAM model." >&2
            exit 1
            ;;
    esac

    install_openwam_deps
    install_flash_attn
}

install_diffusion_model() {
    # PaddleOCR/PaddlePaddle 2.6 is used by the OCR reward and is tested with
    # Python 3.10 in the diffusion (generation) examples.
    PYTHON_VERSION="3.10"
    create_and_sync_venv
    install_common_embodied_deps
    if [ "$INSTALL_PADDLE_GPU" -eq 1 ]; then
        sed '/^paddlepaddle==/d' "$SCRIPT_DIR/embodied/models/diffusion.txt" \
            | uv pip install -r -
        install_paddle_gpu
    else
        if python -c 'from importlib.metadata import version; version("paddlepaddle-gpu")' 2>/dev/null; then
            uv pip uninstall paddlepaddle-gpu
        fi
        uv pip install -r "$SCRIPT_DIR/embodied/models/diffusion.txt"
    fi
    uv pip uninstall pynvml || true
}

install_qwen3_vl_model() {
    create_and_sync_venv
    install_common_embodied_deps

    case "$ENV_NAME" in
        maniskill_libero|libero)
            install_${ENV_NAME}_env
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for Qwen3-VL model." >&2
            exit 1
            ;;
    esac

    install_qwen3_vl_sglang_deps

    select_flash_attn_variant
    if [ "${FA4_KEPT:-0}" -eq 1 ]; then
        drop_fa2_for_fa4
    else
        install_flash_attn
    fi
}

# SGLang Diffusion runtime for embodied evaluation and action RL (--engine sglang).
install_embodied_sglang_runtime() {
    local version="${SGLANG_VERSION:-$EMBODIED_SGLANG_VERSION}"
    install_sglang "$version" diffusion
    local sglang_path sglang_ref="${SGLANG_COSMOS3_GIT_REF:-cf565fafbcb833d7f156f08ff29bd9e5e65c2b3a}"
    sglang_path=$(clone_or_reuse_repo SGLANG_COSMOS3_PATH "$VENV_DIR/sglang-cosmos3" \
        "${GITHUB_PREFIX}https://github.com/FxxxxU/sglang.git" --filter=blob:none --no-checkout)
    if [ -z "${SGLANG_COSMOS3_PATH:-}" ] || [ ! -d "$sglang_path/python" ]; then
        if ! git -C "$sglang_path" cat-file -e "$sglang_ref^{commit}" 2>/dev/null; then
            git -C "$sglang_path" fetch --depth 1 origin "$sglang_ref" >&2
        fi
        git -C "$sglang_path" checkout --detach "$sglang_ref" >&2
    fi
    uv pip install "setuptools>=61.0" "setuptools-scm>=8.0" wheel
    SETUPTOOLS_SCM_PRETEND_VERSION="$version" SGLANG_BUILD_RUST_EXTS=none \
        uv pip install --no-deps --no-build-isolation -e "$sglang_path/python"
    uv pip uninstall pynvml || true
}

install_lerobot() {
    local index_args=()
    mapfile -t index_args < <(platform_index_args)
    env -u UV_TORCH_BACKEND uv pip install "${index_args[@]}" \
        "git+${GITHUB_PREFIX}https://github.com/huggingface/lerobot.git@${LEROBOT_COMMIT}" "$@"
}

install_franka_ros_realworld_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/franka.txt"
    install_lerobot -r "$SCRIPT_DIR/embodied/envs/franka.txt"
    if [ "$SKIP_ROS" -ne 1 ]; then
        if [ "$NO_ROOT" -eq 0 ]; then
            bash $SCRIPT_DIR/embodied/ros_install.sh
        fi
        install_franka_env
    fi
    use_opencv_gui_wheel
}

install_env_only() {
    if [ "$ENV_NAME" = "d4rl" ] || [ "$ENV_NAME" = "simple" ]; then
        PYTHON_VERSION="3.10"
    elif [ "$ENV_NAME" = "arx5" ] && [ "$USER_SET_PYTHON" -eq 0 ]; then
        # The distributed ARX5 SDK contains CPython 3.12 extensions.
        PYTHON_VERSION="3.12"
    fi
    create_and_sync_venv
    SKIP_ROS=${SKIP_ROS:-0}
    # A robot host trains in its env venv, so it takes the same embodied extra,
    # training dependencies and system libraries as a model install.
    case "$ENV_NAME" in
        franka|franka-ros|so101|lekiwi|piper|dosw1|gim_arm|xsquare_turtle2|yam|arx5|ur5e)
            install_common_embodied_deps
            ;;
    esac
    case "$ENV_NAME" in
        d4rl)
            install_d4rl_env
            ;;
        mujoco_warp)
            install_common_embodied_deps
            install_mujoco_warp_env
            ;;
        dummy)
            install_dummy_env
            ;;
        franka)
            install_franka_franky_env
            ;;
        franka-ros)
            install_franka_ros_realworld_env
            ;;
        ur5e)
            install_ur5e_env
            ;;
        xsquare_turtle2)
            install_xsquare_turtle2_env
            ;;
        habitat)
            install_common_embodied_deps
            install_habitat_env
            ;;
        genesis)
            install_common_embodied_deps
            install_genesis_env
            ;;
        embodichain)
            install_common_embodied_deps
            install_embodichain_env
            ;;
        gim_arm)
            install_gim_arm_env
            ;;
        so101)
            install_so101_env
            ;;
        lekiwi)
            install_lekiwi_env
            ;;
        piper)
            install_piper_env
            ;;
        arx5)
            install_arx5_env
            ;;
        dosw1)
            install_dosw1_env
            ;;
        yam)
            install_yam_env
            ;;
        polaris)
            install_polaris_env
            ;;
        supermimic)
            install_common_embodied_deps
            install_supermimic_env
            ;;
        robolab)
            install_common_embodied_deps
            install_robolab_env
            ;;
        simple)
            install_common_embodied_deps
            install_simple_env
            ;;
        rmbench)
            install_common_embodied_deps
            install_rmbench_env
            ;;
        robodojo)
            install_common_embodied_deps
            install_robodojo_env
            ;;
        libero|maniskill_libero)
            install_common_embodied_deps
            install_${ENV_NAME}_env
            ;;
        dexjoco)
            install_common_embodied_deps
            install_dexjoco_env
            install_dexjoco_lerobot
            ;;
        *)
            echo "Environment '$ENV_NAME' is not supported for env-only installation." >&2
            exit 1
            ;;
    esac
}

#=======================ENV INSTALLERS=======================

install_dummy_env() {
    uv sync --extra embodied --active "${PLATFORM_UV_SYNC_ARGS[@]}" --no-install-project
}

# LIBERO and its forks cache absolute paths in ~/.libero, ~/.liberopro and
# ~/.liberoplus on first import and never refresh them, so a config left by an
# earlier install points at assets this venv does not have.
# LIBERO resolves its data paths with os.path.realpath(__file__), so under
# UV_LINK_MODE=symlink (what CI uses) they point into the shared uv cache
# archive, while libero-download-assets writes into site-packages. Reinstall the
# package with copied files so both agree.
materialize_package_files() {
    local dist="$1" ver
    shift
    ver=$(uv pip show "$dist" 2>/dev/null | sed -n 's/^Version: //p')
    [ -n "$ver" ] || return 0
    UV_LINK_MODE=copy uv pip install --force-reinstall --no-deps "$@" "${dist}==${ver}"
}

reset_libero_config() {
    python - <<'EOF'
import importlib

for package in ("libero.libero", "liberopro.liberopro", "liberoplus.liberoplus"):
    try:
        module = importlib.import_module(package)
    except ImportError:
        continue
    module.set_libero_default_path()
    print(f"[install.sh] Reset {package} config paths to the installed package")
EOF
}

retry_cmd() {
    local max=5 delay=15 attempt=1
    until "$@"; do
        if [ "$attempt" -ge "$max" ]; then
            echo "[install.sh] '$*' failed after ${max} attempts" >&2
            return 1
        fi
        local wait=$((delay + RANDOM % 10))
        echo "[install.sh] '$*' failed (attempt ${attempt}/${max}); retrying in ${wait}s" >&2
        sleep "$wait"
        attempt=$((attempt + 1))
        delay=$((delay * 2))
    done
}

install_libero_env() {
    uv pip install rlinf-libero
    materialize_package_files rlinf-libero
    retry_cmd libero-download-assets --skip-existing
    reset_libero_config
}

hf_libero_assets_present() {
    python - <<'EOF'
import importlib
import sys
from pathlib import Path

package = importlib.import_module("libero.libero")
assets_dir = Path(package.__file__).resolve().parent / "assets"
required_dirs = ("articulated_objects", "scenes", "stable_hope_objects")
sys.exit(0 if all((assets_dir / name).is_dir() for name in required_dirs) else 1)
EOF
}

download_hf_libero_assets() {
    python - <<'EOF'
import importlib
import os
from pathlib import Path

from huggingface_hub import snapshot_download

package = importlib.import_module("libero.libero")
assets_dir = Path(package.__file__).resolve().parent / "assets"
snapshot_download(
    repo_id=os.environ.get("LIBERO_ASSETS_REPO", "RLinf/LIBERO-assets"),
    repo_type="dataset",
    local_dir=assets_dir,
)
EOF
}

link_hf_libero_assets() {
    python - "$1" <<'EOF'
import importlib
import os
import shutil
import sys
from pathlib import Path

existing = Path(os.path.expanduser(sys.argv[1])).resolve()
required_dirs = ("articulated_objects", "scenes", "stable_hope_objects")
if not all((existing / name).is_dir() for name in required_dirs):
    raise FileNotFoundError(
        f"LIBERO_ASSET_PATH={existing} is missing required subdirectories {required_dirs}."
    )

package = importlib.import_module("libero.libero")
assets_dir = Path(package.__file__).resolve().parent / "assets"
if assets_dir.resolve() == existing:
    print(f"LIBERO assets already resolve to {existing}; skipping link.")
    raise SystemExit(0)

if assets_dir.is_symlink():
    assets_dir.unlink()
elif assets_dir.is_dir():
    shutil.rmtree(assets_dir)
assets_dir.symlink_to(existing)
print(f"Linked LIBERO assets {assets_dir} -> {existing}")
EOF
}

install_hf_libero_env() {
    materialize_package_files hf-libero
    if hf_libero_assets_present; then
        echo "LIBERO assets already present; skipping download."
    elif [ -n "${LIBERO_ASSET_PATH:-}" ]; then
        link_hf_libero_assets "$LIBERO_ASSET_PATH"
    else
        retry_cmd download_hf_libero_assets
    fi
    reset_libero_config
}

install_maniskill_libero_extras() {
    local maniskill_overrides=()
    if is_aarch64_platform; then
        # PyPI has no aarch64 wheels for ManiSkill's mplib==0.1.1 or for sapien.
        # mplib is only used by ManiSkill's motion-planning examples, and SAPIEN
        # publishes aarch64 wheels on its GitHub releases.
        local override_file sapien_wheel_url
        sapien_wheel_url=$(sapien_aarch64_wheel_url)
        override_file=$(mktemp)
        cat > "$override_file" <<EOF
mplib; platform_machine != 'aarch64'
sapien @ ${sapien_wheel_url}
EOF
        maniskill_overrides=(--override "$override_file")
    fi
    # The largest git fetch in the install; truncates on slow links.
    retry_cmd uv pip install git+${GITHUB_PREFIX}https://github.com/haosulab/ManiSkill.git@v3.0.0b22 "$SAPIEN_SPEC" "${maniskill_overrides[@]}"
    if [ ${#maniskill_overrides[@]} -gt 0 ]; then
        rm -f "${maniskill_overrides[1]}"
        fix_sapien_aarch64_librt
    fi

    bash $SCRIPT_DIR/embodied/download_assets.sh --assets maniskill
}

install_maniskill_libero_env() {
    install_libero_env
    install_maniskill_libero_extras
}

install_mujoco_warp_env() {
    # Pin the verified CUDA 12-compatible stack so driverless Docker builds do
    # not resolve warp-lang>=1.17 (whose wheels require a CUDA 13 driver) or
    # mujoco>=4.2 (which removes MjModel.nefm0dof expected by mujoco-warp 3.17).
    uv pip install "mujoco==3.17.0" "mujoco-warp==3.17.0" "warp-lang==1.16.0"
}

install_d4rl_env() {
    # Install base embodied dependencies first (gym/gymnasium/transformers stack).
    uv sync --extra embodied --active "${PLATFORM_UV_SYNC_ARGS[@]}" --no-install-project

    uv pip install "cython<3.0"
    uv pip install "gym==0.23.1"
    uv pip install "d4rl @ git+${GITHUB_PREFIX}https://github.com/Dps799/D4RL@master"

    # Install MuJoCo 2.1 native library (mujoco-py only provides Python bindings).
    # Upstream 2.1.0 ships x86_64 binaries only; on aarch64 use DeepMind's
    # official 2.1.1 aarch64 release with the mujoco210 layout mujoco-py expects.
    local mujoco_root="${MUJOCO_PATH:-$HOME/.mujoco}"
    local mujoco_dir="$mujoco_root/mujoco210"
    if [ -f "$mujoco_dir/bin/libmujoco210.so" ]; then
        echo "[install_d4rl_env] MuJoCo 2.1.0 already installed at $mujoco_dir, skipping download."
    else
        echo "[install_d4rl_env] Downloading and extracting MuJoCo 2.1..."
        mkdir -p "$mujoco_root"
        local tmpdir archive url extracted rel_path
        tmpdir=$(mktemp -d)
        archive="$tmpdir/mujoco210.tar.gz"
        if is_aarch64_platform; then
            rel_path="google-deepmind/mujoco/releases/download/2.1.1/mujoco-2.1.1-linux-aarch64.tar.gz"
        else
            rel_path="google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz"
        fi
        if [ -n "$GITHUB_PREFIX" ]; then
            url="${GITHUB_PREFIX}github.com/${rel_path}"
        else
            url="https://github.com/${rel_path}"
        fi
        echo "[install_d4rl_env] URL: $url"
        download_ok=0
        if command -v wget &>/dev/null; then
            wget --progress=bar:force --timeout=120 --tries=3 -O "$archive" "$url" && download_ok=1
        elif command -v curl &>/dev/null; then
            curl -fSL --connect-timeout 120 --max-time 600 --retry 3 -o "$archive" "$url" && download_ok=1
        else
            echo "Neither wget nor curl found. Please install one to download MuJoCo." >&2
            rm -rf "$tmpdir"
            exit 1
        fi
        if [ "$download_ok" -ne 1 ]; then
            echo "[install_d4rl_env] Download failed. Try without --use-mirror, or download manually:" >&2
            echo "  $url" >&2
            rm -rf "$tmpdir"
            exit 1
        fi
        tar -xzf "$archive" -C "$tmpdir"
        extracted=$(find "$tmpdir" -mindepth 1 -maxdepth 1 -type d | head -1)
        if [ -n "$extracted" ] && [ -d "$extracted" ]; then
            mv "$extracted" "$mujoco_dir"
        else
            echo "[install_d4rl_env] Unexpected tarball layout. Expected a single top-level directory." >&2
            ls -la "$tmpdir" >&2
            rm -rf "$tmpdir"
            exit 1
        fi
        if is_aarch64_platform; then
            mkdir -p "$mujoco_dir/bin"
            cp -a "$mujoco_dir/lib/." "$mujoco_dir/bin/"
            ln -sf libmujoco.so.2.1.1 "$mujoco_dir/bin/libmujoco210.so"
            ln -sf libmujoco_nogl.so.2.1.1 "$mujoco_dir/bin/libmujoco210nogl.so"
            if [ -d "$mujoco_dir/include/mujoco" ] && [ ! -e "$mujoco_dir/include/mujoco.h" ]; then
                ln -sf "$mujoco_dir/include/mujoco/"*.h "$mujoco_dir/include/"
            fi
        fi
        rm -rf "$tmpdir"
        echo "[install_d4rl_env] MuJoCo 2.1 installed at $mujoco_dir"
    fi
    if ! grep -q "mujoco210/bin" "$VENV_DIR/bin/activate" 2>/dev/null; then
        echo "export LD_LIBRARY_PATH=\"${mujoco_dir}/bin:\$LD_LIBRARY_PATH\"" >> "$VENV_DIR/bin/activate"
    fi

    uv pip install "mujoco-py==2.1.2.14"
    uv pip install "tqdm"
    uv pip install "numpy<2" --force-reinstall
}

install_liberopro_env() {
    uv pip install rlinf-libero rlinf-liberopro
    materialize_package_files rlinf-libero
    materialize_package_files rlinf-liberopro
    retry_cmd libero-download-assets --skip-existing
    retry_cmd liberopro-download-assets --skip-existing
    reset_libero_config
}

install_liberoplus_env() {
    uv pip install rlinf-libero "rlinf-liberoplus>=0.1.3"
    materialize_package_files rlinf-libero
    materialize_package_files rlinf-liberoplus
    retry_cmd libero-download-assets --skip-existing
    export LIBERO_PLUS_ASSETS_REPO="${LIBERO_PLUS_ASSETS_REPO:-RLinf/LIBERO-plus-assets}"
    retry_cmd liberoplus-download-assets --skip-existing
    reset_libero_config
}

install_behavior_env() {
    # Use BEHAVIOR_PATH as the checkout location if set (shared, cloned on first use);
    # otherwise clone into the venv.
    local behavior_dir
    behavior_dir=$(clone_or_reuse_repo BEHAVIOR_PATH "$VENV_DIR/BEHAVIOR-1K" https://github.com/RLinf/BEHAVIOR-1K.git -b RLinf/v3.7.2 --depth 1)

    pushd "$behavior_dir" >/dev/null
    UV_LINK_MODE=hardlink ./setup.sh --omnigibson --bddl --joylo --confirm-no-conda --accept-nvidia-eula --use-uv
    # OmniGibson's eval deps need another commit of lerobot, which is in conflict with which rlinf needs.
    # We actually does not use OmniGibson's lerobot deps, so just install other deps in OmniGibson's eval deps. 
    uv pip install "dm_tree>=0.1.9" "hydra-core>=1.3.2" "websockets>=15.0.1" "msgpack>=1.1.0" "gspread>=6.2.1" "open3d>=0.19.0" av "numpy<2"
    popd >/dev/null
    uv pip uninstall flash-attn || true
    uv pip install ml_dtypes==0.5.3 protobuf==3.20.3
    uv pip install click==8.2.1
    uv pip install llvmlite==0.47.0 numba==0.65.1
    # Re-assert the pin after OmniGibson's setup, which otherwise leaves a torch
    # tree mixing two versions (inductor then fails in _pad_mm_init).
    uv pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
}

install_geniesim_env() {
    local geniesim_path
    geniesim_path=$(clone_or_reuse_repo GENIESIM_PATH "$VENV_DIR/genie_sim" ${GITHUB_PREFIX}https://github.com/AgibotTech/genie_sim.git -b "${GENIESIM_GIT_REF:-v3.5.0}" --depth 1)
    uv pip install "$geniesim_path/source/rlinf_geniesim"
}

install_metaworld_env() {
    # Meta-World 3.0.0 writes an 11-wide weld row. MuJoCo 3.17.0 widened eq_data to 12.
    uv pip install metaworld==3.0.0 "mujoco==3.16.0"
}

install_calvin_env() {
    local calvin_dir
    calvin_dir=$(clone_or_reuse_repo CALVIN_PATH "$VENV_DIR/calvin" https://github.com/mees/calvin.git --recurse-submodules)

    uv pip install wheel cmake==3.18.4.post1 setuptools==57.5.0 wheel==0.45.1
    # NOTE: Use a fork version of pyfasthash that fixes install on Python 3.11
    uv pip install git+${GITHUB_PREFIX}https://github.com/RLinf/pyfasthash.git --no-build-isolation
    uv pip install -e ${calvin_dir}/calvin_env/tacto
    uv pip install -e ${calvin_dir}/calvin_env
    # calvin_models depends on unpinned sentence-transformers; constrain
    # huggingface-hub and transformers in the same resolve so uv does not pull
    # transformers 5.x and kernels (which requires huggingface-hub>=1.x).
    # OpenPI still replaces stock transformers afterwards.
    uv pip install -e ${calvin_dir}/calvin_models "huggingface-hub>=0.34.0,<1.0" "transformers>=4.51,<=4.57.6"
    uv pip install --upgrade hydra-core==1.3.2
}

install_polaris_env() {
    local polaris_dir
    polaris_dir=$(clone_or_reuse_repo POLARIS_PATH "$VENV_DIR/polaris" https://github.com/RLinf/polaris.git --recurse-submodules)
    export OMNI_KIT_ACCEPT_EULA=YES
    if ! grep -q '^export OMNI_KIT_ACCEPT_EULA=' "$VENV_DIR/bin/activate" 2>/dev/null; then
        echo "export OMNI_KIT_ACCEPT_EULA=YES" >> "$VENV_DIR/bin/activate"
    fi

    uv pip install "setuptools<82"
    uv pip install "flatdict==4.0.1" --no-build-isolation
    uv pip install sympy==1.13.3
    uv pip install -e "$polaris_dir"
    
    python - <<'EOF'
import isaacsim
EOF
}

install_robolab_env() {
    if [ "$PLATFORM" != "nvidia" ]; then
        echo "RoboLab requires NVIDIA Isaac Sim; platform '$PLATFORM' is unsupported." >&2
        exit 1
    fi

    local robolab_dir
    robolab_dir=$(clone_or_reuse_repo ROBOLAB_PATH "$VENV_DIR/robolab" https://github.com/NVlabs/RoboLab.git)
    if [ -z "${ROBOLAB_PATH:-}" ]; then
        git -C "$robolab_dir" checkout b6cfcf6ccd2113c4cd1216d35b33024a7d5691da
    fi
    export OMNI_KIT_ACCEPT_EULA=YES

    uv pip install "setuptools<82" wheel
    uv pip install "flatdict==4.0.1" --no-build-isolation
    pushd "$robolab_dir" >/dev/null
    uv pip install -e ".[isaac50]"
    popd >/dev/null
    # Isaac Sim resolves sibling extensions relative to realpath(__file__).
    materialize_package_files isaacsim-kernel
    materialize_package_files omniverse-kit
    uv pip install openpi-client
}

install_simple_env() {
    local simple_dir
    simple_dir=$(clone_or_reuse_repo SIMPLE_PATH "$VENV_DIR/SIMPLE" https://github.com/physical-superintelligence-lab/SIMPLE.git)
    export OMNI_KIT_ACCEPT_EULA=YES
    if ! grep -q '^export OMNI_KIT_ACCEPT_EULA=' "$VENV_DIR/bin/activate" 2>/dev/null; then
        echo "export OMNI_KIT_ACCEPT_EULA=YES" >> "$VENV_DIR/bin/activate"
    fi
    # Checkout the fixed parent revision before initializing its gitlink-pinned
    # submodules; this avoids ever resolving submodules from a moving default branch.
    if [ -z "${SIMPLE_PATH:-}" ]; then
        git -C "$simple_dir" checkout 5e3d6f84e85343e34e9bca8d157f0d7813231185 >&2
        git -C "$simple_dir" submodule update --init --recursive
    fi

    # Isaac Sim resolves its shared extension tree through real file paths.
    UV_LINK_MODE=hardlink uv pip install -r "$SCRIPT_DIR/embodied/envs/simple.txt"
    uv pip install -e "$simple_dir/third_party/unitree_sdk2_python"
    uv pip install -e "$simple_dir/third_party/gear_sonic[sim]"
    uv pip install -e "$simple_dir/third_party/decoupled_wbc[full]"
    uv pip install -e "$simple_dir" --no-deps

    # cuRobo's Git-derived version can change after submodule initialization.
    # Avoid stale wheels; copies survive removal of uv's temporary cache.
    UV_NO_CACHE=1 UV_LINK_MODE=copy \
        UV_PROJECT_ENVIRONMENT="$(realpath "$VENV_DIR")" \
        bash "$simple_dir/scripts/install_curobo.sh"
}

install_isaaclab_env() {
    local isaaclab_dir
    isaaclab_dir=$(clone_or_reuse_repo ISAAC_LAB_PATH "$VENV_DIR/isaaclab" https://github.com/RLinf/IsaacLab)

    pushd ~ >/dev/null
    uv pip install "flatdict==4.0.1" --no-build-isolation
    uv pip install "cuda-toolkit[nvcc]==12.8.0"

    # Force CMake < 4 for egl-probe / robomimic native build compatibility
    uv pip uninstall -y cmake || true
    uv pip install "cmake<4"

    $isaaclab_dir/isaaclab.sh --install
    popd >/dev/null
}

install_robocasa_env() {
    local robocasa_dir
    robocasa_dir=$(clone_or_reuse_repo ROBOCASA_PATH "$VENV_DIR/robocasa" https://github.com/RLinf/robocasa.git)
    
    uv pip install -e "$robocasa_dir"
    uv pip install "${RAY_COMPAT_DEPS[@]}"
    python -m robocasa.scripts.setup_macros
}

install_robocasa365_env() {
    local robocasa_dir
    local assets_path
    local macros_private_path

    robocasa_dir=$(clone_or_reuse_repo ROBOCASA_PATH "$VENV_DIR/robocasa" https://github.com/robocasa/robocasa.git -b main)
    assets_path="$robocasa_dir/robocasa/models/assets"
    macros_private_path="$robocasa_dir/robocasa/macros_private.py"

    if [[ -n "${ROBOCASA_ASSETS_PATH:-}" ]]; then
        mkdir -p "$ROBOCASA_ASSETS_PATH"

        if [[ -d "$assets_path" && ! -L "$assets_path" ]]; then
            echo "[install_robocasa365_env] Copying RoboCasa assets from $assets_path to $ROBOCASA_ASSETS_PATH" >&2
            cp -an "$assets_path/." "$ROBOCASA_ASSETS_PATH/"
        fi

        rm -rf "$assets_path"
    fi

    if [[ -z "${ROBOCASA_PATH:-}" && -d "$robocasa_dir/.git" ]]; then
        git -C "$robocasa_dir" fetch origin main >&2
        git -C "$robocasa_dir" checkout main >&2 || git -C "$robocasa_dir" checkout -B main origin/main >&2
        git -C "$robocasa_dir" pull --ff-only origin main >&2
    fi

    # RoboCasa365 pins lerobot==0.3.3. Do not replace it with the older
    # LeRobot 0.1.0 used by other environments after installing RoboCasa.
    # OpenPI's optional offline data loader still imports lerobot.common;
    # PPO/eval do not use that loader, but SFT co-training needs an API update.
    uv pip install -e "$robocasa_dir"
    uv pip install --no-deps "robosuite @ git+${GITHUB_PREFIX}https://github.com/ARISE-Initiative/robosuite.git@master"
    # robosuite is installed without dependencies to preserve RoboCasa's
    # MuJoCo pin, so install its QP solver requirement explicitly.
    uv pip install "qpsolvers[quadprog]>=4.3.1"
    # New dm-control releases require MuJoCo >=3.8, while RoboCasa pins 3.3.1.
    # 1.0.28 requires MuJoCo >=3.2.7 and also satisfies gym-aloha's lower bound.
    uv pip install --no-deps "dm-control==1.0.28"
    uv pip install --no-deps mujoco==3.3.1
    uv pip install "${RAY_COMPAT_DEPS[@]}"

    if [[ -n "${ROBOCASA_ASSETS_PATH:-}" ]]; then
        rm -rf "$assets_path"
        ln -s "$ROBOCASA_ASSETS_PATH" "$assets_path"

        echo "[install_robocasa365_env] Linked $assets_path -> $ROBOCASA_ASSETS_PATH" >&2
    fi

    if [[ -f "$macros_private_path" ]]; then
        echo "[install_robocasa365_env] Reusing existing $macros_private_path" >&2
    else
        python -m robocasa.scripts.setup_macros
    fi
}

install_franka_env() {
    # Install serl_franka_controller
    # Check if ROS_CATKIN_PATH is set or serl_franka_controllers is already built
    set +euo pipefail
    source /opt/ros/noetic/setup.bash
    set -euo pipefail
    ROS_CATKIN_PATH=$(realpath "$VENV_DIR/franka_catkin_ws")
    LIBFRANKA_VERSION=${LIBFRANKA_VERSION:-0.15.0}
    FRANKA_ROS_VERSION=${FRANKA_ROS_VERSION:-0.10.0}

    mkdir -p "$ROS_CATKIN_PATH/src"

    # Clone necessary repositories
    pushd "$ROS_CATKIN_PATH/src"
    if [ ! -d "$ROS_CATKIN_PATH/src/serl_franka_controllers" ]; then
        git_clone_with_retry https://github.com/rail-berkeley/serl_franka_controllers serl_franka_controllers
    fi
    if [ ! -d "$ROS_CATKIN_PATH/libfranka" ]; then
        git_clone_with_retry -b "${LIBFRANKA_VERSION}" --recurse-submodules https://github.com/frankaemika/libfranka "$ROS_CATKIN_PATH/libfranka"
    fi
    if [ ! -d "$ROS_CATKIN_PATH/src/franka_ros" ]; then
        # Use a fork version that fixes compile issues with newer libfranka using C++17
        git_clone_with_retry -b "${FRANKA_ROS_VERSION}" --recurse-submodules https://github.com/RLinf/franka_ros franka_ros
    fi
    popd >/dev/null

    # franka_control reads realtime_config from its source-tree config on every
    # launch and exposes no launch argument for it, so the file is set here.
    # "ignore" runs libfranka on a kernel without PREEMPT_RT.
    local realtime_config="${FRANKA_REALTIME_CONFIG:-enforce}"
    if [ "$realtime_config" != "enforce" ] && [ "$realtime_config" != "ignore" ]; then
        echo "FRANKA_REALTIME_CONFIG must be 'enforce' or 'ignore' (got '$realtime_config')." >&2
        exit 1
    fi
    sed -i -E "s/^realtime_config: .*/realtime_config: ${realtime_config}/" \
        "$ROS_CATKIN_PATH/src/franka_ros/franka_control/config/franka_control_node.yaml"

    # Build
    pushd "$ROS_CATKIN_PATH"
    # libfranka first
    if [ ! -f "$ROS_CATKIN_PATH/libfranka/build/libfranka.so" ]; then
        mkdir -p "$ROS_CATKIN_PATH/libfranka/build"
        pushd "$ROS_CATKIN_PATH/libfranka/build" >/dev/null
        cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH=/opt/openrobots/lib/cmake -DBUILD_TESTS=OFF ..
        make -j$(nproc)
        popd >/dev/null
    fi
    export LD_LIBRARY_PATH=$ROS_CATKIN_PATH/libfranka/build:/opt/openrobots/lib:$LD_LIBRARY_PATH
    export CMAKE_PREFIX_PATH=$ROS_CATKIN_PATH/libfranka/build:$CMAKE_PREFIX_PATH

    # Then franka_ros
    catkin_make -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DFranka_DIR:PATH=$ROS_CATKIN_PATH/libfranka/build

    # Finally serl_franka_controllers
    catkin_make -DCMAKE_CXX_STANDARD=17 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 --pkg serl_franka_controllers
    popd >/dev/null

    echo "export LD_LIBRARY_PATH=$ROS_CATKIN_PATH/libfranka/build:/opt/openrobots/lib:\$LD_LIBRARY_PATH" >> "$VENV_DIR/bin/activate"
    echo "export CMAKE_PREFIX_PATH=$ROS_CATKIN_PATH/libfranka/build:\$CMAKE_PREFIX_PATH" >> "$VENV_DIR/bin/activate"
    echo "source /opt/ros/noetic/setup.bash" >> "$VENV_DIR/bin/activate"
    echo "source $ROS_CATKIN_PATH/devel/setup.bash" >> "$VENV_DIR/bin/activate"
}

install_franka_franky_env() {
    # Prebuilt franky-control wheel (libfranka bundled), published per
    # libfranka version by the Brunch-Life/franky fork.  LIBFRANKA_VERSION
    # must match your Franka firmware (compatibility matrix:
    # https://frankarobotics.github.io/docs/compatibility.html); defaults
    # to 0.19.0.  Override FRANKY_WHEEL (URL / local path / PyPI spec) when
    # the host cannot reach github.com.
    local LIBFRANKA_VERSION="${LIBFRANKA_VERSION:-0.19.0}"
    if [ -z "${FRANKY_WHEEL:-}" ]; then
        if [ "$(uname -m)" != "x86_64" ]; then
            echo "Prebuilt franky-control wheels are x86_64 only (this host is $(uname -m)); set FRANKY_WHEEL to a wheel built for it." >&2
            exit 1
        fi
        case "$LIBFRANKA_VERSION" in
            0.15.0|0.19.0) ;;
            *)
                echo "No prebuilt franky-control wheel for libfranka ${LIBFRANKA_VERSION} (available: 0.15.0, 0.19.0). Use --env franka-ros for ROS, or set FRANKY_WHEEL." >&2
                exit 1
                ;;
        esac
    fi
    uv pip install -r "$SCRIPT_DIR/embodied/envs/franka.txt"
    local PYTAG
    PYTAG=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
    local FRANKY_WHEEL="${FRANKY_WHEEL:-${GITHUB_PREFIX}https://github.com/Brunch-Life/franky/releases/download/wheels-libfranka-${LIBFRANKA_VERSION}/franky_control-1.1.3-${PYTAG}-${PYTAG}-manylinux_2_28_x86_64.whl}"
    echo "Installing franky-control (libfranka $LIBFRANKA_VERSION): $FRANKY_WHEEL"
    # --no-deps keeps the Franka requirements' pins (e.g. numpy<2); letting pip
    # re-resolve them breaks Ray pickling across nodes.
    uv pip install --reinstall-package franky-control --no-deps "$FRANKY_WHEEL"
    install_lerobot -r "$SCRIPT_DIR/embodied/envs/franka.txt"
    # Ruiyan dexterous-hand and data-glove drivers.
    uv pip install "RLinf-dexterous-hands[glove]"
    use_opencv_gui_wheel
}

install_arx5_env() {
    local requirements="$SCRIPT_DIR/embodied/envs/arx5.txt"
    uv pip install -r "$requirements"
    install_lerobot -r "$requirements"
    # Resolve Diffusers/Hub against the Transformers pin from the embodied extra.
    uv pip install "diffusers>=0.27.2,<0.40" "huggingface-hub>=0.34.0,<1.0"
    use_opencv_gui_wheel
}

install_ur5e_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/ur5e.txt"
    install_lerobot -r "$SCRIPT_DIR/embodied/envs/ur5e.txt"
    # The SDK's example dependencies and NumPy pin conflict with OpenPI.
    uv pip install --no-deps "pyorbbecsdk2==2.1.2"
    use_opencv_gui_wheel
}

install_piper_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/piper.txt"
    local index_args=()
    mapfile -t index_args < <(platform_index_args)
    env -u UV_TORCH_BACKEND uv pip install "${index_args[@]}" \
        "pyAgxArm @ git+${GITHUB_PREFIX}https://github.com/agilexrobotics/pyAgxArm.git@4b0f06585db3324222616999afeda9037df2e8bd"
}

install_supermimic_amd_env() {
    local rocm_path="${ROCM_PATH:-/opt/rocm}"
    if [ ! -x "$rocm_path/bin/hipcc" ]; then
        echo "[install.sh] SuperMimic AMD needs a ROCm SDK with hipcc; set ROCM_PATH (found ${rocm_path})." >&2
        exit 1
    fi
    local warp_path
    warp_path=$(clone_or_reuse_repo SUPERMIMIC_WARP_PATH "$VENV_DIR/warp-rocm" \
        "${GITHUB_PREFIX}https://github.com/ROCm/warp.git")
    if [ -z "${SUPERMIMIC_WARP_PATH:-}" ]; then
        git -C "$warp_path" checkout 36ed75aa65f837a78b20d1a3a1ac08cfe1fc7b71
    fi
    pushd "$warp_path"
    # Follow ROCm/warp's gfx942 Docker recipe, including its HIP compiler flags.
    python build_lib.py --rocm-path "$rocm_path" \
        --hip-arch "${SUPERMIMIC_HIP_ARCH:-gfx942}" \
        --hipcc-options="-Xarch_device -fno-inline"
    uv pip install --reinstall-package warp-lang .
    popd
    uv pip install "amdsmi<=${ROCM_VERSION}" -r "$SCRIPT_DIR/embodied/envs/supermimic_amd.txt"
}

# PyPI's warp-lang 1.18.0 is a CUDA 13 build and is invisible to an older
# driver; warp's GitHub release also ships the +cu12 build of that version.
install_supermimic_env() {
    case "$PLATFORM" in
        amd)
            install_supermimic_amd_env
            return
            ;;
        nvidia) ;;
        *)
            echo "[install.sh] supermimic supports nvidia or experimental amd; got platform=${PLATFORM}." >&2
            exit 1
            ;;
    esac
    local cuda_mm cuda_major
    cuda_mm=$(detect_cuda_major_minor) || {
        echo "Could not detect the CUDA version of the installed torch." >&2
        exit 1
    }
    cuda_major="${cuda_mm%% *}"
    if [ "$cuda_major" -lt 13 ]; then
        local arch wheel_tag
        arch=$(uname -m)
        case "$arch" in
            x86_64) wheel_tag="manylinux_2_28_x86_64" ;;
            aarch64|arm64) wheel_tag="manylinux_2_34_aarch64" ;;
            *)
                echo "[install.sh] no CUDA 12 Warp wheel for architecture ${arch}." >&2
                exit 1
                ;;
        esac
        uv pip install "warp-lang @ ${GITHUB_PREFIX}https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-${wheel_tag}.whl"
    else
        uv pip install "warp-lang==1.18.0"
    fi
    uv pip install -r "$SCRIPT_DIR/embodied/envs/supermimic.txt"
}

install_so101_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/so101.txt"
    local index_args=()
    mapfile -t index_args < <(platform_index_args)
    env -u UV_TORCH_BACKEND uv pip install "${index_args[@]}" \
        "lerobot[feetech]>=0.4.1,<0.7"
    # OpenPI currently requires NumPy 1.x; reassert the bound after LeRobot's
    # dependency resolution so installing the robot stack cannot upgrade it.
    uv pip install "numpy<2"
    use_opencv_gui_wheel
}

install_lekiwi_env() {
    # Feetech wheel motors over lerobot and OpenCV cameras: the same
    # dependency set the SO-101 uses, keeping the headless OpenCV build
    # because the base captures frames and never opens a window.
    install_so101_env
    use_opencv_headless_wheel
}

install_xsquare_turtle2_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/xsquare_turtle2.txt"
    install_lerobot
    uv pip install git+${GITHUB_PREFIX}https://github.com/RLinf/xsquare_turtle_basics.git
    use_opencv_gui_wheel
}

install_gim_arm_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/gim_arm.txt"
}

install_robodojo_env() {
    # The runtime distribution owns the simulator stack: Isaac Sim 5.1, the
    # IsaacLab fork RoboDojo tracks, cuRobo and the Torch family they need.
    # Installing it here keeps those pins out of the rest of the environment.
    if [[ "${PLATFORM}" != "nvidia" ]]; then
        echo "RoboDojo currently requires --platform nvidia and a CUDA GPU." >&2
        exit 1
    fi
    if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
        echo "RoboDojo currently supports Linux x86_64 only." >&2
        exit 1
    fi

    local override_file="$SCRIPT_DIR/embodied/envs/robodojo-override.txt"
    local runtime_ref="${ROBODOJO_RUNTIME_REF:-}"
    local isaaclab_ref curobo_ref
    local isaaclab_dir
    local use_external_isaaclab=0
    local assets_root="${ROBODOJO_ASSETS_ROOT:-$(dirname "$SCRIPT_DIR")/data/robodojo}"
    local index_args=()
    mapfile -t index_args < <(platform_index_args)
    index_args+=(--extra-index-url https://pypi.nvidia.com)

    if [[ ! -f "${override_file}" ]]; then
        echo "Missing RoboDojo compatibility overrides: ${override_file}" >&2
        exit 1
    fi
    # The override file owns the source pins; bump them there only.
    isaaclab_ref=$(sed -n 's|.*IsaacLab\.git@\([0-9a-f]\{40\}\).*|\1|p' "$override_file" | awk 'NR == 1')
    curobo_ref=$(sed -n 's|.*curobo\.git@\([0-9a-f]\{40\}\).*|\1|p' "$override_file" | awk 'NR == 1')
    if [[ -z "$runtime_ref" ]]; then
        runtime_ref=$(sed -n 's/^# runtime-ref: //p' "$override_file" | awk 'NR == 1')
    fi
    if [[ -z "$runtime_ref" || -z "$isaaclab_ref" || -z "$curobo_ref" ]]; then
        echo "Could not read the RoboDojo runtime/IsaacLab/cuRobo pins from ${override_file}." >&2
        exit 1
    fi
    if [[ -n "${ROBODOJO_ISAACLAB_PATH:-}" ]]; then
        use_external_isaaclab=1
    fi

    # Isaac Sim needs the EULA flag at import time. Keep it in the venv so
    # later eval/training shells work without another undocumented setup step.
    export OMNI_KIT_ACCEPT_EULA=YES
    export ROBODOJO_ASSETS_ROOT="${assets_root}"
    if [[ -z "${TERM:-}" || "${TERM}" == "dumb" ]]; then
        export TERM=xterm-256color
    fi
    if ! grep -q '^export OMNI_KIT_ACCEPT_EULA=' "$VENV_DIR/bin/activate" 2>/dev/null; then
        echo "export OMNI_KIT_ACCEPT_EULA=YES" >> "$VENV_DIR/bin/activate"
    fi
    local escaped_assets_root
    printf -v escaped_assets_root '%q' "${assets_root}"
    if grep -q '^export ROBODOJO_ASSETS_ROOT=' "$VENV_DIR/bin/activate" 2>/dev/null; then
        sed -i '/^export ROBODOJO_ASSETS_ROOT=/d' "$VENV_DIR/bin/activate"
    fi
    echo "export ROBODOJO_ASSETS_ROOT=\${ROBODOJO_ASSETS_ROOT:-${escaped_assets_root}}" >> "$VENV_DIR/bin/activate"

    # Torch comes from apply_env_default_torch (2.7.0 on the platform's wheel
    # index) before this function runs. TORCH_CUDA_ARCH_LIST only affects the
    # IsaacLab and cuRobo extensions built below.
    set_torch_cuda_arch_list

    # cuRobo derives its version from git through setuptools_scm. Install it
    # first so the metadata and wheel stages both see it; otherwise uv prepares
    # 0.0.0 metadata and rejects the wheel named with the SCM version.
    uv pip install --no-config --prerelease=allow "setuptools_scm==10.3.4"

    # cuRobo is pinned to the revision the RoboDojo runtime was validated with.
    # ``--no-config`` keeps these installs on the runtime's own pins: the
    # simulator stack must resolve from the upstream compatibility overrides,
    # not from the repository's override-dependencies.
    uv pip install --no-config --prerelease=allow --no-build-isolation \
        --overrides "$override_file" \
        "nvidia-curobo[cu12] @ git+${GITHUB_PREFIX}https://github.com/yuechen0614/curobo.git@${curobo_ref}"

    # The runtime package pulls in the simulator stack and the Torch family it
    # needs. Bump ``# runtime-ref`` in the override file after revalidating.
    uv pip install --no-config --prerelease=allow \
        --overrides "$override_file" "${index_args[@]}" \
        "rlinf-robodojo-runtime @ git+${GITHUB_PREFIX}https://github.com/RLinf/RoboDojo.git@${runtime_ref}"
    # isaacsim-kernel owns isaacsim/__init__.py, which finds the Isaac Sim root
    # with realpath(__file__); under CI's UV_LINK_MODE=symlink that resolves
    # into the uv cache archive, where the extensions sibling wheels install
    # beside it are missing. Copy just this package so the lookup stays in
    # site-packages.
    materialize_package_files isaacsim-kernel --no-config "${index_args[@]}"
    # RLinf and RoboDojo resolve different OpenCV distributions. Keep one GUI
    # wheel so cv2 cannot be silently replaced by an ABI-incompatible variant.
    use_opencv_gui_wheel

    # IsaacLab's wheel intentionally contains only isaaclab/__init__.py. The
    # extension metadata and modules live beside the source package, so the
    # runtime's three IsaacLab dependencies must be installed editable on top.
    # The fork is pinned to the revision the runtime was validated with; the
    # commit is read from the override file above.
    isaaclab_dir=$(clone_or_reuse_repo \
        ROBODOJO_ISAACLAB_PATH \
        "$VENV_DIR/robodojo-isaaclab" \
        "https://github.com/yuechen0614/IsaacLab.git")
    if [ "$use_external_isaaclab" -eq 0 ]; then
        if ! git -C "$isaaclab_dir" cat-file -e "${isaaclab_ref}^{commit}" 2>/dev/null; then
            git -C "$isaaclab_dir" fetch --depth 1 origin "$isaaclab_ref"
        fi
        git -C "$isaaclab_dir" checkout --detach "$isaaclab_ref"
    elif [ "$(git -C "$isaaclab_dir" rev-parse HEAD 2>/dev/null || true)" != "$isaaclab_ref" ]; then
        echo "ROBODOJO_ISAACLAB_PATH=$isaaclab_dir is not the RoboDojo-validated IsaacLab commit ${isaaclab_ref}; check it out or unset ROBODOJO_ISAACLAB_PATH." >&2
        exit 1
    fi
    uv pip install --no-config --no-deps --no-build-isolation \
        -e "$isaaclab_dir/source/isaaclab" \
        -e "$isaaclab_dir/source/isaaclab_assets" \
        -e "$isaaclab_dir/source/isaaclab_tasks"
    export ROBODOJO_ISAACLAB_SOURCE="$isaaclab_dir/source"

    python - <<'PY'
import json
import os
from importlib.metadata import distribution
from pathlib import Path

import torch
from robodojo_runtime import source_root
from robodojo_runtime.bridge import VectorEnv  # noqa: F401 - RLinf's entry point

if not torch.cuda.is_available():
    print("[install.sh] WARNING: PyTorch cannot see a CUDA GPU; RoboDojo needs one at runtime.")
assert source_root().is_dir(), "RoboDojo source tree is missing."
isaaclab = Path(os.environ["ROBODOJO_ISAACLAB_SOURCE"]) / "isaaclab/config/extension.toml"
assert isaaclab.is_file(), "IsaacLab source tree is missing extension.toml."
direct_url = json.loads(distribution("isaaclab").read_text("direct_url.json"))
assert direct_url["url"].startswith("file://"), "isaaclab is not an editable install."
print("[install.sh] RoboDojo environment verified.")
PY
}

install_robotwin_env() {
    # pytorch3d, warp-lang and curobo are CUDA-only, and TORCH_CUDA_ARCH_LIST exists solely
    # for them. RoboTwin itself runs without all three once the task config selects
    # planner_backend=mplib, so only require CUDA on platforms that can build them.
    local build_curobo_stack=0
    if [ "$PLATFORM" = "nvidia" ]; then
        build_curobo_stack=1
        set_torch_cuda_arch_list
    else
        echo "[install.sh] ${PLATFORM}: skipping pytorch3d/warp-lang/curobo (CUDA-only)."
        echo "[install.sh] Set planner_backend: mplib in the task config; curobo is unavailable."
    fi

    # RoboTwin imports trimesh and h5py directly. curobo also depends on trimesh,
    # but curobo is installed on NVIDIA only. On aarch64, SAPIEN comes from
    # GitHub releases and mplib is built from source.
    if is_aarch64_platform; then
        local sapien_wheel_url
        sapien_wheel_url=$(sapien_aarch64_wheel_url)
        retry_cmd uv pip install "sapien @ ${sapien_wheel_url}"
        fix_sapien_aarch64_librt
        maybe_build_mplib_from_source
        uv pip install gymnasium==0.29.1 av open3d zarr openai trimesh h5py
    else
        uv pip install mplib==0.2.1 gymnasium==0.29.1 av open3d zarr openai trimesh h5py "$SAPIEN_SPEC"
    fi

    if [ "$build_curobo_stack" -eq 1 ]; then
        uv pip install git+${GITHUB_PREFIX}https://github.com/facebookresearch/pytorch3d.git@v0.7.9  --no-build-isolation
        # cuRobo derives its version from git through setuptools_scm; install it before
        # building with --no-build-isolation so metadata and wheel versions match.
        uv pip install warp-lang==1.11.1 "setuptools_scm>=6.2"
        uv pip install git+${GITHUB_PREFIX}https://github.com/NVlabs/curobo.git@v0.7.8 --no-build-isolation
    fi

    # patch sapien and mplib for robotwin
    SAPIEN_LOCATION=$(uv pip show sapien | grep 'Location' | awk '{print $2}')/sapien
    # Adjust some code in wrapper/urdf_loader.py
    URDF_LOADER=$SAPIEN_LOCATION/wrapper/urdf_loader.py
    # ----------- before -----------
    # 667         with open(urdf_file, "r") as f:
    # 668             urdf_string = f.read()
    # 669 
    # 670         if srdf_file is None:
    # 671             srdf_file = urdf_file[:-4] + "srdf"
    # 672         if os.path.isfile(srdf_file):
    # 673             with open(srdf_file, "r") as f:
    # 674                 self.ignore_pairs = self.parse_srdf(f.read())
    # ----------- after  -----------
    # 667         with open(urdf_file, "r", encoding="utf-8") as f:
    # 668             urdf_string = f.read()
    # 669 
    # 670         if srdf_file is None:
    # 671             srdf_file = urdf_file[:-4] + ".srdf"
    # 672         if os.path.isfile(srdf_file):
    # 673             with open(srdf_file, "r", encoding="utf-8") as f:
    # 674                 self.ignore_pairs = self.parse_srdf(f.read())
    sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $URDF_LOADER

    MPLIB_LOCATION=$(uv pip show mplib | grep 'Location' | awk '{print $2}')/mplib
    # Adjust some code in planner.py
    # ----------- before -----------
    # 807             if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:
    # 808                 return {"status": "screw plan failed"}
    # ----------- after  ----------- 
    # 807             if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:
    # 808                 return {"status": "screw plan failed"}
    PLANNER=$MPLIB_LOCATION/planner.py
    sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $PLANNER
}

install_rmbench_env() {
    if [ "$PLATFORM" != "nvidia" ]; then
        echo "RMBench evaluation requires NVIDIA CUDA for its CuRobo expert planner." >&2
        exit 1
    fi

    set_torch_cuda_arch_list
    uv pip install 'numpy<2' 'opencv-python<4.12' sapien==3.0.0b1 mplib==0.2.1 \
        gymnasium==0.29.1 open3d==0.18.0 transforms3d==0.4.2 toppra==0.6.3 \
        trimesh h5py warp-lang==1.12.0 'setuptools_scm>=6.2'
    uv pip install git+${GITHUB_PREFIX}https://github.com/NVlabs/curobo.git@v0.7.8 --no-build-isolation
}

install_frankasim_env() {
    local serldir
    serldir=$(clone_or_reuse_repo SERL_PATH "$VENV_DIR/serl" https://github.com/RLinf/serl.git -b RLinf/franka-sim)
    uv pip install -e "$serldir/franka_sim"
    uv pip install -r "$serldir/franka_sim/requirements.txt"
}

install_embodichain_env() {
    # Only dexsim-engine needs wheels from the vendor package server.
    # TensorDict 0.15 rejects get_proprioception()[:, active_joint_ids]: the
    # joint axis is a feature dim, and CartPole init fails with IndexError.
    uv pip install "embodichain==0.3.0" "tensordict>=0.6,<0.15" \
        --find-links http://pyp.open3dv.site:2345/simple/dexsim-engine/ \
        --trusted-host pyp.open3dv.site
}

install_dosw1_env() {
    uv pip install -r "$SCRIPT_DIR/embodied/envs/dosw1.txt"

    # Install DOSW1 SDK. The wheel / airbot_api source are pre-deployed on the
    # DOS-W1 robot under ~/dos_w1/airbot by default; on a generic server they
    # are usually absent. Users may override the paths via env vars:
    #   DOSW1_SDK_WHEEL  - path to airbot_py-*.whl
    #   DOSW1_API_PATH   - path to the airbot_api source tree
    # If the paths are missing, we skip the SDK install with a warning so the
    # rest of the env still gets set up (e.g. for server-side training runs
    # that talk to the robot over gRPC and do not need the local SDK).
    local dosw1_sdk_wheel="${DOSW1_SDK_WHEEL:-$HOME/dos_w1/airbot/5.1.6/airbot_py-5.1.6-py3-none-any.whl}"
    local dosw1_api_path="${DOSW1_API_PATH:-$HOME/dos_w1/airbot/airbot_api}"

    if [ -f "$dosw1_sdk_wheel" ]; then
        uv pip install "$dosw1_sdk_wheel"
    else
        echo "[dosw1] WARNING: DOSW1 SDK wheel not found at '$dosw1_sdk_wheel'." >&2
        echo "[dosw1] WARNING: Skipping 'airbot_py' install. Set DOSW1_SDK_WHEEL to the wheel path if you need the local SDK." >&2
    fi

    if [ -d "$dosw1_api_path" ]; then
        uv pip install -e "$dosw1_api_path"
    else
        echo "[dosw1] WARNING: DOSW1 airbot_api source not found at '$dosw1_api_path'." >&2
        echo "[dosw1] WARNING: Skipping 'airbot_api' install. Set DOSW1_API_PATH to the source directory if you need the local SDK." >&2
    fi
}

install_yam_env() {
    uv pip install \
        --build-constraint "$SCRIPT_DIR/embodied/envs/yam-build-constraints.txt" \
        -r "$SCRIPT_DIR/embodied/envs/yam.txt" "$@"
    install_lerobot "$@"
    use_opencv_gui_wheel
}

install_habitat_env() {
    local habitat_sim_dir
    habitat_sim_dir=$(clone_or_reuse_repo HABITAT_SIM_PATH "$VENV_DIR/habitat" https://github.com/facebookresearch/habitat-sim.git -b v0.3.3 --recurse-submodules)
    if [ -d "$habitat_sim_dir/build" ]; then
        rm -rf $habitat_sim_dir/build
    fi
    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    uv pip install "$habitat_sim_dir" --config-settings="--build-option=--headless" --config-settings="--build-option=--with-bullet"
    uv pip install $habitat_sim_dir/build/deps/magnum-bindings/src/python/

    local habitat_lab_dir
    # Use a fork version of habitat-lab that fixes Python 3.11 compatibility issues
    habitat_lab_dir=$(clone_or_reuse_repo HABITAT_LAB_PATH "$VENV_DIR/habitat-lab" https://github.com/RLinf/habitat-lab.git -b v0.3.3 --recurse-submodules)
    uv pip install -e $habitat_lab_dir/habitat-lab
    uv pip install -e $habitat_lab_dir/habitat-baselines
}

install_genesis_env() {
    echo "Installing Genesis environment dependencies..."
    uv pip install "transformers==4.57.6"
    uv pip install "cuda-python==12.9.6"
    uv pip install "genesis-world==0.4.5"
    uv pip install "pyglet==2.1.14"
    uv pip install "matplotlib==3.10.8"

    uv pip install "torch==2.8.0"
    uv pip install "torchvision==0.23.0"
    uv pip install "torchaudio==2.8.0"
    uv pip install "torchcodec==0.6"
}

install_opensora_world_model() {
    # Clone opensora repository
    local opensora_dir
    opensora_dir=$(clone_or_reuse_repo OPENSORA_PATH "$VENV_DIR/opensora" ${GITHUB_PREFIX}https://github.com/RLinf/opensora.git)
    
    uv pip install -e "$opensora_dir"
    
    # xformers embeds the torch version in its local label; 0.0.35 ships
    # wheels for torch 2.11. Install it against the resolved torch build.
    uv pip install "xformers==0.0.35"

    # Install remaining opensora dependencies (xformers handled above).
    uv pip install -r $SCRIPT_DIR/embodied/models/opensora.txt
    install_tensornvme
    echo "export LD_LIBRARY_PATH=~/.tensornvme/lib:\$LD_LIBRARY_PATH" >> "$VENV_DIR/bin/activate"
    install_apex
}

# Empty per-package uv cache inside the venv, for rebuilds that must not clean the
# shared cache (other venvs may symlink into it).
fresh_uv_cache() {
    local dir
    dir="$(realpath "$VENV_DIR")/.uv-fresh-cache/$1"
    rm -rf "$dir"
    mkdir -p "$dir"
    printf '%s\n' "$dir"
}

install_tensornvme() {
    local url="git+${GITHUB_PREFIX}https://github.com/fangqi-Zhu/TensorNVMe.git"
    uv pip install "$url" --no-build-isolation

    local tnvme_env=(env "LD_LIBRARY_PATH=$HOME/.tensornvme/lib:${LD_LIBRARY_PATH:-}")
    if ! "${tnvme_env[@]}" python -c "import tensornvme._C" >/dev/null 2>&1; then
        echo "[install.sh] tensornvme does not load against this torch; rebuilding."
        UV_CACHE_DIR="$(fresh_uv_cache tensornvme)" \
            uv pip install "$url" --no-build-isolation --reinstall-package tensornvme
        "${tnvme_env[@]}" python -c "import tensornvme._C" >/dev/null 2>&1 \
            || echo "[install.sh] WARNING: tensornvme still does not import; expected without a GPU, otherwise check the torch ABI."
    fi
}

install_wan_world_model() {
    local wan_dir
    wan_dir=$(clone_or_reuse_repo WAN_PATH "$VENV_DIR/wan" https://github.com/RLinf/diffsynth-studio.git)
    uv pip install -e "$wan_dir"
    uv pip install -r $SCRIPT_DIR/embodied/models/wan.txt
}

install_roboverse_env() {
    local roboverse_dir
    roboverse_dir=$(clone_or_reuse_repo ROBOVERSE_PATH "$VENV_DIR/roboverse" https://github.com/tiny-xie/roboverse.git)
    uv pip install -e "${roboverse_dir}[mujoco]"
    if [ "$PLATFORM" = "nvidia" ]; then
        uv pip install git+${GITHUB_PREFIX}https://github.com/facebookresearch/pytorch3d.git@v0.7.9 --no-build-isolation
    else
        echo "[install.sh] Skipping CUDA-only pytorch3d on platform=${PLATFORM}; RoboVerse uses metasim.utils.math."
    fi
    uv pip install -e "${roboverse_dir}[sapien3]"
    uv pip install -e "${roboverse_dir}[genesis]"
    
    local pyroki_dir
    pyroki_dir=$(clone_or_reuse_repo PYROKI_PATH "$roboverse_dir/pyroki" https://github.com/chungmin99/pyroki.git)
    uv pip install -e "$pyroki_dir"
    uv pip install "numpy==1.26.4" --force-reinstall
    uv pip install "mujoco==3.3.7" "dm-control==1.0.34" --force-reinstall
}

install_dexjoco_env() {
    local dexjoco_dir
    local dexjoco_ref="${DEXJOCO_GIT_REF:-8d23b0fab23b17a58c4b55f3942e17013aaf8267}"
    local use_external_dexjoco=0
    if [ -n "${DEXJOCO_PATH:-}" ]; then
        use_external_dexjoco=1
    fi

    dexjoco_dir=$(clone_or_reuse_repo DEXJOCO_PATH "$VENV_DIR/dexjoco" https://github.com/brave-eai/dexjoco.git --filter=blob:none --no-checkout)
    if [ "$use_external_dexjoco" -eq 0 ] || [ ! -f "$dexjoco_dir/dexjoco/pyproject.toml" ]; then
        if ! git -C "$dexjoco_dir" cat-file -e "$dexjoco_ref^{commit}" 2>/dev/null; then
            git -C "$dexjoco_dir" fetch --depth 1 origin "$dexjoco_ref" >&2
        fi
        git -C "$dexjoco_dir" checkout --detach "$dexjoco_ref" >&2
    fi

    uv pip install -e "$dexjoco_dir/dexjoco"
}

install_dexjoco_lerobot() {
    # LeRobot 0.4.4 and datasets 4 read the LeRobot v3 demonstrations;
    # rerun-sdk 0.22 keeps NumPy 1 for OpenPI.
    local override_file
    override_file=$(mktemp)
    echo "rerun-sdk==0.22.1" > "$override_file"
    uv pip install "lerobot==0.4.4" "$@" --override "$override_file"
    rm -f "$override_file"
    pushd ~ >/dev/null
    uv pip install --no-deps "datasets==4.1.1"
    popd >/dev/null
}

#=======================AGENTIC INSTALLER=======================

# TE's setup.py deletes build_tools/ from uv's cached sdist, so rebuilds from the
# shared cache fail; retry from a fresh cache.
uv_install_te_from_source() {
    if NVTE_PYTORCH_FORCE_BUILD=TRUE uv pip install --no-build-isolation "$@"; then
        return 0
    fi
    echo "[install.sh] transformer-engine-torch build failed; retrying from a fresh sdist..."
    NVTE_PYTORCH_FORCE_BUILD=TRUE UV_CACHE_DIR="$(fresh_uv_cache transformer-engine-torch)" \
        uv pip install --no-build-isolation "$@"
}

install_te_2_17() {
    local torch_cu_major te_extra
    torch_cu_major=$(python - <<'EOF'
import torch

cuda = torch.version.cuda or ""
print(cuda.split(".")[0] if cuda else "")
EOF
)
    if [ -z "$torch_cu_major" ]; then
        echo "[install.sh] ERROR: torch has no CUDA build; cannot install transformer-engine." >&2
        exit 1
    fi
    te_extra="core_cu${torch_cu_major}"
    if [ "$torch_cu_major" != "12" ]; then
        echo "[install.sh] Installing TE 2.17.0 (${te_extra})..."
        uv_install_te_from_source "transformer-engine[pytorch,${te_extra}]==2.17.0"
        echo "[install.sh] TE 2.17.0 installed."
        return 0
    fi

    echo "[install.sh] Installing TE 2.17.0 (${te_extra}, source build with nvcc)..."
    uv pip install --no-build-isolation "transformer-engine[${te_extra}]==2.17.0"
    uv pip install einops onnx onnxscript packaging pydantic nvdlfw-inspect
    uv_install_te_from_source --no-deps --no-binary transformer-engine-torch \
        "transformer-engine-torch==2.17.0"
    if uv pip show transformer-engine-cu13 >/dev/null 2>&1; then
        echo "[install.sh] ERROR: transformer-engine-cu13 present on a CUDA 12 torch; its core would shadow the cu12 one." >&2
        exit 1
    fi
    echo "[install.sh] TE 2.17.0 installed."
}

install_mbridge() {
    # megatron-bridge needs Python 3.12. --no-deps keeps torch and nemo-toolkit
    # untouched but also drops nvidia-modelopt, which megatron.bridge imports.
    # The old rlinf-megatron-bridge fork owns the same files, so remove it first.
    echo "[install.sh] Installing megatron-bridge 0.5.0 (PyPI wheel)..."
    uv pip uninstall rlinf-megatron-bridge || true
    uv pip install --no-deps "megatron-bridge==0.5.0"
    uv pip install "nvidia-modelopt==0.45.0"
    # Megatron's GDN layers use FLA's kernels and normalization modules.
    uv pip install "fla-core==0.6.0"
    # megatron-bridge depends on qwen-vl-utils for Qwen-VL datasets (--no-deps drops it).
    uv pip install "qwen-vl-utils==0.0.14"

    # transformers>=5.19 ships a built-in qwen3_asr config; megatron-bridge 0.5.0
    # registers qwen3_asr without exist_ok=True and raises ValueError on import.
    # Write via temp file + os.replace so uv hardlinks/symlinks into the shared
    # cache are broken instead of mutated in place (or failing on a read-only cache).
    # Drop this workaround once megatron-bridge fixes the registration upstream.
    python - <<'EOF'
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

spec = importlib.util.find_spec("megatron.bridge")
if spec and spec.submodule_search_locations:
    target = Path(spec.submodule_search_locations[0]) / "models/qwen3_asr/hf_qwen3_asr/__init__.py"
    if target.is_file():
        text = target.read_text(encoding="utf-8")
        updated = text
        for line in (
            'AutoConfig.register("qwen3_asr", Qwen3ASRConfig)',
            "AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)",
            "AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)",
        ):
            updated = updated.replace(line, f"{line[:-1]}, exist_ok=True)")
        if updated != text:
            mode = (target.stat().st_mode & 0o777) | 0o200
            fd, tmp_path = tempfile.mkstemp(
                dir=target.parent, prefix=".hf_qwen3_asr_", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(updated)
                os.chmod(tmp_path, mode)
                os.replace(tmp_path, target)
            except BaseException:
                os.unlink(tmp_path)
                raise
        elif "exist_ok=True" not in updated:
            print(
                f"[install.sh] WARNING: expected qwen3_asr registration lines "
                f"not found in {target}; exist_ok=True workaround not applied.",
                file=sys.stderr,
            )
EOF

    local mbridge_ver modelopt_ver
    mbridge_ver=$(uv pip show megatron-bridge 2>/dev/null | awk '/^Version:/{print $2}')
    modelopt_ver=$(uv pip show nvidia-modelopt 2>/dev/null | awk '/^Version:/{print $2}')
    echo "[install.sh] megatron-bridge ${mbridge_ver} + nvidia-modelopt ${modelopt_ver} installed."
}

# A venv carries exactly one flash-attention variant. FA2 and FA4 both own
# flash_attn/cute/, so installing both leaves a half-FA2, half-FA4 module tree
# whose imports fail, and with them `import transformer_engine.pytorch`.
#
# The engine requirements pull FA4; FA2 comes later from install_flash_attn.
# FA4 backward is sm90+ only, so on sm<90 drop FA4 and let install_flash_attn
# add FA2. Docker builds usually have no GPU and cannot probe the device; set
# UNINSTALL_FA4=1 to take the FA2 path without detection.
#
# Sets FA4_KEPT=1 when FA4 stays, which tells install_agentic to skip FA2.
select_flash_attn_variant() {
    FA4_KEPT=0
    # Only the sglang requirements carry FA4; a vllm venv never has one to keep.
    if ! uv pip show flash-attn-4 >/dev/null 2>&1; then
        echo "[install.sh] flash-attn-4 is not installed; this venv uses FA2."
        return 0
    fi
    if [ "$UNINSTALL_FA4" -eq 1 ]; then
        echo "[install.sh] UNINSTALL_FA4=1: uninstalling flash-attn-4 → this venv uses FA2."
        uv pip uninstall flash-attn-4 || true
        return 0
    fi
    local gpu_cc
    gpu_cc=$(python -c "import torch;print(torch.cuda.get_device_capability(0)[0])" 2>/dev/null || true)
    if [ -z "$gpu_cc" ]; then
        echo "[install.sh] WARNING: Could not detect GPU compute capability; keeping FA4. Set UNINSTALL_FA4=1 to drop it (needed for sm<90 images)."
        FA4_KEPT=1
        return 0
    fi
    if [ "$gpu_cc" -lt 9 ]; then
        echo "[install.sh] GPU sm${gpu_cc} < sm90: FA4 backward unsupported, uninstalling flash-attn-4 → this venv uses FA2."
        uv pip uninstall flash-attn-4 || true
    else
        echo "[install.sh] GPU sm${gpu_cc} >= sm90: FA4 usable, keeping flash-attn-4."
        FA4_KEPT=1
    fi
}

# Drop an FA2 that landed next to FA4, and restore the FA4 files that removing
# it takes along. A no-op when FA2 was never installed.
drop_fa2_for_fa4() {
    uv pip show flash-attn >/dev/null 2>&1 || return 0
    local fa4_ver
    fa4_ver=$(uv pip show flash-attn-4 2>/dev/null | awk '/^Version:/{print $2}')
    echo "[install.sh] flash-attn-4 is installed; removing flash-attn (FA2) so only one variant remains."
    uv pip uninstall flash-attn || true
    [ -n "$fa4_ver" ] && uv pip install --no-deps --reinstall "flash-attn-4==${fa4_ver}"
}

# TE 2.17's .so files carry no RPATH, so the venv's NVIDIA libs must precede a
# stale system libnccl.
setup_nccl_env() {
    local nvlib
    nvlib="$(python -c 'import nvidia; print(nvidia.__path__[0])' 2>/dev/null || true)"
    if [ -z "$nvlib" ]; then
        echo "[install.sh] WARNING: nvidia package not found in venv; skipping NCCL env setup."
        return 0
    fi
    if grep -q "^# RLinf NCCL fix$" "$VENV_DIR/bin/activate" 2>/dev/null; then
        return 0
    fi
    cat >> "$VENV_DIR/bin/activate" <<EOF

# RLinf NCCL fix
export LD_LIBRARY_PATH="\$(ls -d ${nvlib}/*/lib 2>/dev/null | tr '\n' ':')\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF
    echo "[install.sh] NCCL LD_LIBRARY_PATH export added to $VENV_DIR/bin/activate."
}

install_agentic() {
    local engine engine_ver mcore018_stack=0
    engine=$(effective_engine)
    engine_ver=$(effective_engine_version)
    if engine_uses_mcore018_stack; then
        mcore018_stack=1
        echo "[install.sh] ${engine} ${engine_ver} runs on torch ${TORCH_VERSION:-2.11}: using TE 2.17, mcore 0.18, megatron-bridge."
    fi

    local engine_req
    engine_req=$(agentic_requirements_file "$engine" "$engine_ver")

    uv sync --extra agentic --active "${PLATFORM_UV_SYNC_ARGS[@]}" --no-install-project
    if [ "$engine" = "sglang" ]; then
        install_sglang "$engine_ver"
    else
        install_engine_requirements "$engine_req"
    fi
    echo "[install.sh] Installed engine: $(basename "$engine_req")"
    uv pip check || echo "[install.sh] WARNING: dependency conflicts reported above"
    if [ "$NO_ROOT" -eq 0 ]; then
        bash $SCRIPT_DIR/sys_deps.sh "$PLATFORM"
    fi

    # Megatron-LM
    # Use MEGATRON_PATH as the checkout location if set (shared, cloned on first use);
    # otherwise clone into the venv.
    local megatron_branch="core_r0.13.0"
    # megatron-bridge 0.5.0 needs mcore 0.18+.
    [ "$mcore018_stack" -eq 1 ] && megatron_branch="core_r0.18.0"
    local megatron_dir
    megatron_dir=$(clone_or_reuse_repo MEGATRON_PATH "$VENV_DIR/Megatron-LM" https://github.com/NVIDIA/Megatron-LM.git -b "$megatron_branch")

    echo "export PYTHONPATH=$(realpath "$megatron_dir"):\$PYTHONPATH" >> "$VENV_DIR/bin/activate"

    # If TEST_BUILD is 1, skip the heavy transformer-engine build (megatron.txt
    # pins TE 2.1.0; the mcore 0.18 stack builds TE 2.17 instead).
    if [ "$TEST_BUILD" -ne 1 ]; then
        if [ "$mcore018_stack" -eq 1 ]; then
            if [ -f /etc/profile.d/cuda.sh ]; then
                source /etc/profile.d/cuda.sh
            fi
            install_te_2_17
        else
            uv pip install -r $SCRIPT_DIR/agentic/megatron.txt --no-build-isolation
        fi
    fi

    if [ "$mcore018_stack" -eq 1 ]; then
        # megatron-bridge requires Python 3.12; an explicit --python below that
        # still gets the rest of the stack, just without Megatron-Bridge models.
        if python -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
            install_mbridge
        else
            echo "[install.sh] WARNING: skipping megatron-bridge, which needs Python 3.12 (venv has $(python -V 2>&1))." >&2
        fi
        select_flash_attn_variant
        setup_nccl_env
    fi

    # --transformers / --xgrammar (and the version derived from --sglang) win
    # over the engine's own pins.
    [ -n "$TRANSFORMERS_VERSION" ] && uv pip install "transformers==${TRANSFORMERS_VERSION}"
    [ -n "$XGRAMMAR_VERSION" ] && uv pip install "xgrammar==${XGRAMMAR_VERSION}"

    install_apex
    if [ "${FA4_KEPT:-0}" -eq 1 ]; then
        drop_fa2_for_fa4
    else
        install_flash_attn
    fi
    uv pip uninstall pynvml || true
}

#=======================DOCUMENTATION INSTALLER=======================

install_docs() {
    # Sphinx mocks RLinf's runtime dependencies (docs/autodoc_mock.py), so the
    # docs venv only needs Sphinx and its extensions.
    create_or_activate_venv
    uv pip install -r "$SCRIPT_DIR/docs/requirements.txt"
}

main() {
    parse_args "$@"
    if [ "$INSTALL_PADDLE_GPU" -eq 1 ] \
        && { [ "$TARGET" != "embodied" ] || [ "$MODEL" != "diffusion" ]; }; then
        echo "--paddle-gpu is only supported with 'embodied --model diffusion'." >&2
        exit 1
    fi
    validate_python_version
    if [ "$TARGET" = "docs" ]; then
        setup_mirror
        install_docs
        return 0
    fi
    validate_engine
    apply_model_default_torch
    apply_env_default_torch
    apply_agentic_torch_default
    configure_platform
    if [ "$TARGET" = "agentic" ]; then
        # Fail fast if the requested engine version has no build for the
        # resolved CUDA line, before patching pyproject.toml or creating a venv.
        agentic_requirements_file "$(effective_engine)" "$(effective_engine_version)" >/dev/null
    fi
    apply_env_torch_source
    setup_mirror
    apply_torch_override

    case "$TARGET" in
        embodied)
            # validate --model
            if [ -n "$MODEL" ]; then
                if [[ ! " ${SUPPORTED_MODELS[*]} " =~ " $MODEL " ]]; then
                    echo "Unknown embodied model: $MODEL. Supported models: ${SUPPORTED_MODELS[*]}" >&2
                    exit 1
                fi
            fi
            # check --env is set and supported
            if [ -n "$ENV_NAME" ]; then
                if [[ ! " ${SUPPORTED_ENVS[*]} " =~ " $ENV_NAME " ]]; then
                    echo "Unknown environment: $ENV_NAME. Supported environments: ${SUPPORTED_ENVS[*]}" >&2
                    exit 1
                fi
            elif [[ "$MODEL" != "dreamzero" && "$MODEL" != "fastwam" && "$MODEL" != "diffusion" ]]; then
                echo "--env must be specified when target=embodied." >&2
                exit 1
            fi

            case "$MODEL" in
                openvla)
                    install_openvla_model
                    ;;
                openvla-oft)
                    install_openvla_oft_model
                    ;;
                openpi)
                    install_openpi_model
                    ;;
                psi0)
                    install_psi0_model
                    ;;
                pi0_fast)
                    install_pi0_fast_model
                    ;;
                molmoact2)
                    install_molmoact2_model
                    ;;
                starvla)
                    install_starvla_model
                    ;;
                gr00t)
                    install_gr00t_model
                    ;;
                gr00t_n1d6)
                    install_gr00t_n1d6_model
                    ;;
                gr00t_n1d7)
                    install_gr00t_n1d7_model
                    ;;
                dexbotic)
                    install_dexbotic_model
                    ;;
                lingbotvlav2)
                    install_lingbot_vla_v2_model
                    ;;
                lingbotvla)                  
                    install_lingbot_vla_model 
                    ;;
                abot_m0)
                    install_abot_m0_model
                    ;;
                dreamzero)
                    install_dreamzero_model
                    ;;
                fastwam)
                    install_fastwam_model
                    ;;
                cosmos3)
                    install_cosmos3_model
                    ;;
                openwam)
                    install_openwam_model
                    ;;
                qwen3_vl)
                    install_qwen3_vl_model
                    ;;
                diffusion)
                    install_diffusion_model
                    ;;
                evo1)
                    install_evo1_model
                    ;;
                "")
                    install_env_only
                    ;;
            esac
            if [ "$ENGINE" = "phyai" ]; then
                install_phyai_runtime
            elif [ "$ENGINE" = "sglang" ]; then
                install_embodied_sglang_runtime
            fi
            ;;
        agentic)
            # mcore 0.18 stacks (torch 2.11 / 2.14) need Python 3.12. Older engine
            # stacks keep 3.11 (no cp312 flash-attn/apex wheels); a venv over a
            # vendor image's site-packages keeps the image interpreter.
            if [ "$USER_SET_PYTHON" -eq 0 ] && [ "$PLATFORM_SYSTEM_SITE_PACKAGES" -eq 0 ] && engine_uses_mcore018_stack; then
                PYTHON_VERSION="3.12.12"
            fi
            create_and_sync_venv
            install_agentic
            ;;
        *)
			echo "Unknown target: $TARGET" >&2
			echo "Supported targets: ${SUPPORTED_TARGETS[*]}" >&2
            exit 1
            ;;
    esac

    install_platform_extras
    # Env/model installs may have changed the protobuf runtime or gencode.
    echo "[install.sh] Ensuring ${RAY_COMPAT_DEPS[*]} for Ray dashboard/agent"
    uv pip install "${RAY_COMPAT_DEPS[@]}"
    restore_pyproject
    if [ -z "$NO_INSTALL_RLINF_CMD" ]; then
        uv pip install -e "$REPO_ROOT" --no-deps
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

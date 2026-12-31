ARG BUILD_TARGET=embodied
ARG TARGETARCH
# Hardware platform for the install: nvidia (default), amd (ROCm), ascend (CANN),
# musa (Moore Threads), kunlun (Kunlunxin), or metax (MetaX MACA).
ARG PLATFORM=nvidia
# Per-platform runtime versions. Override these for common CUDA/ROCm/CANN bumps, or
# override the full base-image args below for a different image family/Ubuntu.
ARG CUDA_VER=12.8.1
ARG ROCM_VER=7.2
ARG ROCM_ARCHS=gfx90a;gfx942
ARG CANN_VER=9.1.1-910b
ARG MUSA_VER=v2.1.5-musa4.3.7
ARG KUNLUN_VER=v1.8.1
ARG UBUNTU_VER=22.04
# Reason-image only. A venv carries one flash-attention variant: FA2 and FA4
# share the flash_attn package. FA4 backward is sm90+ and Docker builds cannot
# probe the GPU, so the default drops flash-attn-4 and installs FA2, which also
# runs on Ampere (e.g. A100). Pass --build-arg UNINSTALL_FA4=0 to build the FA4
# image for Hopper or newer; it ships FA4 and no FA2.
ARG UNINSTALL_FA4=1
# Registry prefix for the Docker Hub base images, with a trailing slash.
# Empty pulls from Docker Hub; set e.g. REGISTRY_MIRROR=m.daocloud.io/docker.io/ when it is unreachable.
ARG REGISTRY_MIRROR=
ARG NVIDIA_BASE_IMAGE=${REGISTRY_MIRROR}nvidia/cuda:${CUDA_VER}-cudnn-devel-ubuntu${UBUNTU_VER}
ARG AMD_BASE_IMAGE=${REGISTRY_MIRROR}rocm/dev-ubuntu-${UBUNTU_VER}:${ROCM_VER}-complete
# Ascend lives on Huawei SWR, not Docker Hub.
ARG ASCEND_BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:${CANN_VER}-ubuntu${UBUNTU_VER}-py3.11
# MUSA lives on the Moore Threads registry, not Docker Hub.
ARG MUSA_BASE_IMAGE=registry.mthreads.com/mcctest/ai/training-suite:${MUSA_VER}
# KUNLUN lives on the Kunlunxin registry, not Docker Hub.
ARG KUNLUN_BASE_IMAGE=hub.kunlunxin.com/public/kunlita/xav-rlinf:${KUNLUN_VER}
# MetaX lives on the MetaX registry (e.g. mxcr.io), not Docker Hub. The base
# image must carry the MACA stack with a CUDA-compatible MACA build of torch
# preinstalled, mirroring the MUSA flow. Replace the default namespace with
# your registry's image when building.
ARG METAX_BASE_IMAGE=cr.metax-tech.com/opensource/public-library/maca-pytorch:3.8.3.3-torch2.10-py312-ubuntu24.04-amd64

##################################################################################################
# Platform base resolution (NVIDIA, AMD/ROCm, Ascend/CANN, Moore Threads/MUSA)
##################################################################################################
FROM ${NVIDIA_BASE_IMAGE} AS base-image-platform-nvidia
FROM ${AMD_BASE_IMAGE} AS base-image-platform-amd
ARG ROCM_ARCHS
ENV AMDGPU_TARGETS=${ROCM_ARCHS}
ENV GPU_ARCHS=${ROCM_ARCHS}
ENV HCC_AMDGPU_TARGET=${ROCM_ARCHS}
ENV PYTORCH_ROCM_ARCH=${ROCM_ARCHS}
ENV AMD_VISIBLE_DEVICES=all
FROM ${ASCEND_BASE_IMAGE} AS base-image-platform-ascend
ENV ASCEND_VISIBLE_DEVICES=all
FROM ${MUSA_BASE_IMAGE} AS base-image-platform-musa
ENV MTHREADS_VISIBLE_DEVICES=all
ENV MTHREADS_DRIVER_CAPABILITIES=all
FROM ${KUNLUN_BASE_IMAGE} AS base-image-platform-kunlun
FROM ${METAX_BASE_IMAGE} AS base-image-platform-metax
# MACA environment variables follow the MetaX MACA container conventions
# (see e.g. the modelscope Metax Dockerfiles for reference). MACA_VISIBLE_DEVICES
# is deliberately left to the runtime: this MACA stack does not honour "all"
# and only accepts explicit device indices, so the launcher sets it per run.
ENV MACA_MPS_MODE=1
# mcPyTorch otherwise materialises 4D tensors in NHWC layout, which
# breaks the P2P contiguity assumption in the collective layer.
ENV PYTORCH_DEFAULT_NCHW=1

##################################################################################################
# Base images for different build targets — all derive from the platform base
##################################################################################################
FROM base-image-platform-${PLATFORM} AS base-image-reason
FROM base-image-platform-${PLATFORM} AS base-image-embodied-maniskill_libero
FROM base-image-platform-${PLATFORM} AS base-image-embodied-behavior-openvlaoft
FROM base-image-platform-${PLATFORM} AS base-image-embodied-behavior-openpi
FROM base-image-platform-${PLATFORM} AS base-image-embodied-metaworld
FROM base-image-platform-${PLATFORM} AS base-image-embodied-calvin
FROM base-image-platform-${PLATFORM} AS base-image-embodied-robocasa
FROM base-image-platform-${PLATFORM} AS base-image-embodied-robocasa365
FROM base-image-platform-${PLATFORM} AS base-image-embodied-isaaclab
FROM base-image-platform-${PLATFORM} AS base-image-embodied-robotwin
FROM base-image-platform-${PLATFORM} AS base-image-embodied-rmbench
FROM base-image-platform-${PLATFORM} AS base-image-embodied-opensora
FROM base-image-platform-${PLATFORM} AS base-image-embodied-frankasim
FROM base-image-platform-${PLATFORM} AS base-image-embodied-wan
FROM base-image-platform-${PLATFORM} AS base-image-embodied-liberopro
FROM base-image-platform-${PLATFORM} AS base-image-embodied-liberoplus
FROM base-image-platform-${PLATFORM} AS base-image-embodied-embodichain
FROM base-image-platform-${PLATFORM} AS base-image-embodied-roboverse
FROM base-image-platform-${PLATFORM} AS base-image-embodied-polaris
FROM base-image-platform-${PLATFORM} AS base-image-embodied-robolab
FROM base-image-platform-${PLATFORM} AS base-image-embodied-genesis
FROM base-image-platform-${PLATFORM} AS base-image-embodied-mujoco_warp
FROM base-image-platform-${PLATFORM} AS base-image-embodied-dexjoco
FROM base-image-platform-${PLATFORM} AS base-image-embodied-geniesim
FROM base-image-platform-${PLATFORM} AS base-image-embodied-simple
FROM base-image-platform-${PLATFORM} AS base-image-embodied-franka
FROM base-image-platform-${PLATFORM} AS base-image-embodied-supermimic
FROM base-image-platform-${PLATFORM} AS base-image-embodied-libero-qwen3_8


##################################################################################################
# Select base image according to BUILD_TARGET
##################################################################################################
FROM base-image-$BUILD_TARGET AS base-image
ARG PLATFORM
ENV RLINF_PLATFORM=${PLATFORM}


##################################################################################################
# System-level setup (apt, mirrors, basic tools)
##################################################################################################
ARG TARGETARCH
ARG NO_MIRROR
SHELL ["/bin/bash", "-c"]
ENV NO_MIRROR=${NO_MIRROR}
ENV DEBIAN_FRONTEND=noninteractive
RUN if [ "$NO_MIRROR" != "1" ]; then \
        if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
            if [ "$TARGETARCH" = "arm64" ]; then \
                sed -i 's@//ports.ubuntu.com@//mirrors.ustc.edu.cn@g' /etc/apt/sources.list.d/ubuntu.sources; \
            else \
                sed -i \
                    -e 's@//.*archive.ubuntu.com@//mirrors.ustc.edu.cn@g' \
                    -e 's@//security.ubuntu.com@//mirrors.ustc.edu.cn@g' \
                    /etc/apt/sources.list.d/ubuntu.sources; \
            fi; \
        elif [ "$TARGETARCH" = "arm64" ]; then \
            sed -i \
                -e 's@//ports.ubuntu.com/\? @//ports.ubuntu.com/ubuntu-ports @g' \
                -e 's@//ports.ubuntu.com@//mirrors.ustc.edu.cn@g' \
                /etc/apt/sources.list; \
        else \
            sed -i \
                -e 's@//.*archive.ubuntu.com@//mirrors.ustc.edu.cn@g' \
                -e 's@//security.ubuntu.com@//mirrors.ustc.edu.cn@g' \
                /etc/apt/sources.list; \
        fi; \
    fi
# The runit integration package depends on the base distribution's repositories.
RUN apt-get update && \
    if apt-cache show runit-systemd >/dev/null 2>&1; then \
        RUNIT_PKG=runit-systemd; \
    else \
        RUNIT_PKG=runit-run; \
    fi && \
    apt-get install -y --no-install-recommends \
            git vim libibverbs-dev liblz4-dev libzstd-dev openssh-server sudo runit tmux \
            build-essential python3-dev cmake pkg-config iproute2 pciutils python3 python3-pip \
            wget unzip curl "${RUNIT_PKG}"


##################################################################################################
# Python / pip / uv setup
##################################################################################################

ENV PIP_INDEX=${NO_MIRROR:+"https://pypi.org/simple/"}
ENV PIP_INDEX=${PIP_INDEX:-"https://mirrors.ustc.edu.cn/pypi/simple"}
ENV UV_DEFAULT_INDEX=${NO_MIRROR:+"https://pypi.org/simple/"}
ENV UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX:-"https://mirrors.ustc.edu.cn/pypi/simple"}
ENV INSTALL_MIRROR_OPTION=${NO_MIRROR:+" "}
ENV INSTALL_MIRROR_OPTION=${INSTALL_MIRROR_OPTION:-"--use-mirror"}
ENV HF_ENDPOINT=${NO_MIRROR:+"https://huggingface.co"}
ENV HF_ENDPOINT=${HF_ENDPOINT:-"https://hf-mirror.com"}
# GitHub proxy for install.sh under --use-mirror. Empty keeps its default,
# https://gh-proxy.com/.
ARG GITHUB_PREFIX=
ENV GITHUB_PREFIX=${GITHUB_PREFIX}

RUN pip config set global.index-url ${PIP_INDEX}
RUN python3 -m pip install -i ${PIP_INDEX} --upgrade pip setuptools wheel uv

ENV HF_HOME=/opt/.cache/huggingface
RUN mkdir -p $HF_HOME

ENV UV_PATH=/opt/venv
RUN mkdir $UV_PATH
WORKDIR $UV_PATH

ENV UV_LINK_MODE=hardlink
ENV UV_CACHE_DIR=$UV_PATH/.cache
ENV UV_PYTHON_INSTALL_DIR=${UV_PATH}/.python


##################################################################################################
# Project requirements
##################################################################################################
COPY ./pyproject.toml $UV_PATH/pyproject.toml
COPY ./requirements $UV_PATH/requirements


##################################################################################################
# Utilities: switch_env
##################################################################################################
RUN cat <<EOF > /usr/local/bin/switch_env
#!/bin/bash
if [ -z "\$1" ]; then
    echo "Usage: switch_env <env_name>"
    exit 1
fi
if [ ! -d "${UV_PATH}/\$1" ]; then
    echo "Environment \$1 does not exist in ${UV_PATH}."
    exit 1
fi
source ${UV_PATH}/\$1/bin/activate
EOF
RUN chmod +x /usr/local/bin/switch_env


##################################################################################################
# Reason image
##################################################################################################
FROM base-image AS reason-image

# One venv per rollout engine: sglang and vllm pin the same kernel libraries
# (nvidia-cutlass-dsl, flashinfer, tilelang, tokenspeed-mla) to different
# versions, so sharing a venv means whichever is installed second downgrades the
# other's kernels. Activate `reason-vllm` for vLLM rollout.
ARG UNINSTALL_FA4
ENV UNINSTALL_FA4=${UNINSTALL_FA4}
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} agentic --venv reason --engine sglang && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} agentic --venv reason-vllm --engine vllm

# Set default env
RUN echo "source ${UV_PATH}/reason/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied common base (shared by all embodied environments)
##################################################################################################
FROM base-image AS embodied-common-image

# Embodied NVIDIA_DRIVER_CAPABILITIES
ENV NVIDIA_DRIVER_CAPABILITIES="all"


##################################################################################################
# Utilities: asset linking & downloading
##################################################################################################
RUN cat <<EOF > /usr/local/bin/link_assets
#!/bin/bash
if [ -d /opt/assets/.maniskill ]; then
    if [ -d ~/.maniskill ]; then
        rm -rf ~/.maniskill
    fi
    ln -s /opt/assets/.maniskill ~/.maniskill
fi
if [ -d /opt/assets/.sapien ]; then
    if [ -d ~/.sapien ]; then
        rm -rf ~/.sapien
    fi
    ln -s /opt/assets/.sapien ~/.sapien
fi
mkdir -p ~/.cache
if [ -d /opt/assets/.cache/openpi ]; then
    if [ -d ~/.cache/openpi ]; then
        rm -rf ~/.cache/openpi
    fi
    ln -s /opt/assets/.cache/openpi ~/.cache/openpi
fi
EOF
RUN chmod +x /usr/local/bin/link_assets

RUN cp $UV_PATH/requirements/embodied/download_assets.sh /usr/local/bin/download_assets
RUN chmod +x /usr/local/bin/download_assets


##################################################################################################
# Embodied: ManiSkill / Libero
##################################################################################################
FROM embodied-common-image AS embodied-maniskill_libero-image

# Install the model envs; every platform builds the same image. FastWAM supports
# LIBERO but not ManiSkill.
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla --model openvla --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv gr00t --model gr00t --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv gr00t_n1d6 --model gr00t_n1d6 --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv gr00t_n1d7 --model gr00t_n1d7 --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv dexbotic --model dexbotic --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv starvla --model starvla --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv abot_m0 --model abot_m0 --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv dreamzero --model dreamzero --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv molmoact2 --model molmoact2 --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv evo1 --model evo1 --env maniskill_libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv fastwam --model fastwam --env libero && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openwam --model openwam --env libero

RUN source switch_env openvla && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets maniskill,openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openvla/bin/activate" >> ~/.bashrc

FROM embodied-common-image AS embodied-behavior-openvlaoft-image

# Install openvla-oft env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env behavior

# omnigibson downloads assets to /tmp during initialization
RUN source switch_env openvla-oft && python -c "import omnigibson as og; cfg={}; og.Environment(cfg); og.shutdown()" || exit 0

# Set default env
RUN echo "source ${UV_PATH}/openvla-oft/bin/activate" >> ~/.bashrc

FROM embodied-common-image AS embodied-behavior-openpi-image

# Install openpi env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env behavior

# omnigibson downloads assets to /tmp during initialization
RUN source switch_env openpi && python -c "import omnigibson as og; cfg={}; og.Environment(cfg); og.shutdown()" || exit 0

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: MetaWorld
##################################################################################################
FROM embodied-common-image AS embodied-metaworld-image

# Install openvla-oft and openpi envs
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env metaworld && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env metaworld

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: CALVIN
##################################################################################################
FROM embodied-common-image AS embodied-calvin-image

# Clone the CALVIN env repo once into a shared path; both models below reuse it.
ENV CALVIN_PATH=/opt/envs/calvin

# Install openvla-oft and openpi envs
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env calvin && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env calvin

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: RoboCasa
##################################################################################################
FROM embodied-common-image AS embodied-robocasa-image

# Install openpi env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env robocasa

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: RoboCasa365
##################################################################################################
FROM embodied-common-image AS embodied-robocasa365-image

RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env robocasa365

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: IsaacLab
##################################################################################################
FROM embodied-common-image AS embodied-isaaclab-image

# Clone the IsaacLab env repo once into a shared path; both models below reuse it.
ENV ISAAC_LAB_PATH=/opt/envs/isaaclab

# Install gr00t env, and openpi env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv gr00t --model gr00t --env isaaclab && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env isaaclab

# Set default env
RUN echo "source ${UV_PATH}/gr00t/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: Franka
##################################################################################################
FROM embodied-common-image AS embodied-franka-image

# franky-control ships libfranka inside a prebuilt wheel and bundles the
# installer's default libfranka (0.19.0), and every Franky install carries the
# dexterous-hand dependencies. Each model venv adds that policy to the same
# Franky stack. The legacy ROS Noetic backend needs Ubuntu 20.04, so it is not
# part of this image; install it natively with --env franka-ros.
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv franky --env franka && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla --model openvla --env franka && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env franka && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env franka && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv gr00t --model gr00t --env franka

RUN echo "source ${UV_PATH}/franky/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: RoboTwin
##################################################################################################
FROM embodied-common-image AS embodied-robotwin-image

# Install openvla-oft, openpi, lingbotvla, and lingbotvlav2 envs
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env robotwin && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env robotwin && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv lingbotvla --model lingbotvla --env robotwin && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv lingbotvlav2 --model lingbotvlav2 --env robotwin

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openvla-oft/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: RMBench
##################################################################################################
FROM embodied-common-image AS embodied-rmbench-image

RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env rmbench && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv rmbench-sim --env rmbench

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc


##################################################################################################
# Embodied: OpenSora
##################################################################################################
FROM embodied-common-image AS embodied-opensora-image

# Install openvla-oft env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env opensora

# Set default env
RUN echo "source ${UV_PATH}/openvla-oft/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: WAN
##################################################################################################
FROM embodied-common-image AS embodied-wan-image

# Install openvla-oft env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env wan

# Set default env
RUN echo "source ${UV_PATH}/openvla-oft/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: FrankaSim
##################################################################################################
FROM embodied-common-image AS embodied-frankasim-image

# Install openvla env
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla --model openvla --env frankasim

# Set default env
RUN echo "source ${UV_PATH}/openvla/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: EmbodiChain
##################################################################################################
FROM embodied-common-image AS embodied-embodichain-image

RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv embodichain --env embodichain

RUN echo "source ${UV_PATH}/embodichain/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: LIBERO-Pro
##################################################################################################
FROM embodied-common-image AS embodied-liberopro-image

# Install openvla-oft env for LIBERO-Pro
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env liberopro

# Set default env
RUN echo "source ${UV_PATH}/openvla-oft/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: LIBERO-Plus
##################################################################################################
FROM embodied-common-image AS embodied-liberoplus-image

# Install openvla-oft and fastwam envs for LIBERO-Plus
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openvla-oft --model openvla-oft --env liberoplus && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv fastwam --model fastwam --env liberoplus

# Set default env
RUN echo "source ${UV_PATH}/openvla-oft/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: RoboVerse
##################################################################################################
FROM embodied-common-image AS embodied-roboverse-image

# Install openpi env for RoboVerse
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env roboverse

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: Polaris
##################################################################################################
FROM embodied-common-image AS embodied-polaris-image

# Install openpi env for Polaris
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env polaris

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: RoboLab
##################################################################################################
FROM embodied-common-image AS embodied-robolab-image

ENV OMNI_KIT_ACCEPT_EULA=YES

RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env robolab

RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: Psi0 + SIMPLE
##################################################################################################
FROM embodied-common-image AS embodied-simple-image

ENV OMNI_KIT_ACCEPT_EULA=YES
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} \
    embodied --venv psi0 --model psi0 --env simple

RUN echo "source ${UV_PATH}/psi0/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: Genesis
##################################################################################################
FROM embodied-common-image AS embodied-genesis-image

# Install genesis env (MLP/CNN policy, no VLA model)
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv genesis --env genesis

# Set default env
RUN echo "source ${UV_PATH}/genesis/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: MuJoCo Warp
##################################################################################################
FROM embodied-common-image AS embodied-mujoco_warp-image

RUN test "${RLINF_PLATFORM}" = nvidia && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} \
        embodied --venv mujoco_warp --env mujoco_warp

RUN echo "source ${UV_PATH}/mujoco_warp/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: GenieSim client (simulator server runs separately)
##################################################################################################
FROM embodied-common-image AS embodied-geniesim-image

ENV UV_TORCH_BACKEND=cu128
RUN test "${RLINF_PLATFORM}" = nvidia && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} \
        --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi \
        --env geniesim

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

ENV OPENPI_DATA_HOME=/root/.cache/openpi
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: SuperMimic
##################################################################################################
FROM embodied-common-image AS embodied-supermimic-image

# Install the SuperMimic env (MuJoCo Warp G1, no VLA model)
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv supermimic --env supermimic

# Set default env
RUN echo "source ${UV_PATH}/supermimic/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: DexJoCo
##################################################################################################
FROM embodied-common-image AS embodied-dexjoco-image

# Install dexjoco (CNN policy) and openpi envs
RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv dexjoco --env dexjoco && \
    bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} embodied --venv openpi --model openpi --env dexjoco

RUN source switch_env openpi && download_assets ${INSTALL_MIRROR_OPTION} --dir /opt/assets --assets openpi
RUN link_assets

# Set default env
RUN echo "source ${UV_PATH}/openpi/bin/activate" >> ~/.bashrc

##################################################################################################
# Embodied: LIBERO + Qwen3.8-27B (torch 2.14.1, sglang 0.5.22, transformers 5.19.0)
##################################################################################################
FROM embodied-common-image AS embodied-libero-qwen3_8-image

# Docker builds cannot see a GPU. The default drops flash-attn-4 and installs
# FA2, which runs on Ampere (e.g. A100). Pass --build-arg UNINSTALL_FA4=0 to
# keep FA4 for Hopper or newer.
ARG UNINSTALL_FA4
ENV UNINSTALL_FA4=${UNINSTALL_FA4}
# sglang 0.5.22 and torch 2.14.1 ship CUDA 13 wheels only.
ENV UV_TORCH_BACKEND=cu130

RUN bash requirements/install.sh ${INSTALL_MIRROR_OPTION} --platform ${RLINF_PLATFORM} \
    embodied --venv qwen3_8 --model qwen3_8 --env libero \
    --torch 2.14.1 --sglang 0.5.22 --transformers 5.19.0

RUN echo "source ${UV_PATH}/qwen3_8/bin/activate" >> ~/.bashrc

##################################################################################################
# Final image selection
##################################################################################################
FROM ${BUILD_TARGET}-image AS final-image


##################################################################################################
# Cleanup & runtime defaults
##################################################################################################
RUN uv cache prune
RUN rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

CMD ["/bin/bash"]

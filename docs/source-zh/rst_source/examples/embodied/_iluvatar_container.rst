天数智芯 CoreX 复用官方 CoreX PyTorch 镜像中预装的 PyTorch。使用 ``iluvatar`` runtime 启动容器，使容器可以访问驱动库与设备：

.. code-block:: bash

   export COREX_IMAGE=registry.iluvatar.com.cn:10443/release/pytorch:2.10.0-5.0.0_py3.12-corex.5.0.0-ubuntu24.04
   docker run -it --rm --runtime=iluvatar \
      --ipc=host --shm-size=64g --network=host \
      -e IX_VISIBLE_DEVICES=all \
      -v "$PWD":/workspace/RLinf -w /workspace/RLinf \
      "$COREX_IMAGE" bash

安装模型环境前，先确认设备可用：

.. code-block:: bash

   ixsmi
   python -c "import torch; print(torch.cuda.device_count())"

如需从当前代码构建包含预装模型环境的 RLinf 镜像，在宿主机运行 BuildKit（构建 RoboTwin SFT 镜像时，将 ``embodied-maniskill_libero`` 替换为 ``embodied-robotwin``）：

.. code-block:: bash

   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
      --build-arg PLATFORM=iluvatar \
      --build-arg COREX_VER=5.0.0 \
      --build-arg BUILD_TARGET=embodied-maniskill_libero \
      -t rlinf:embodied-maniskill_libero-corex5.0.0 .

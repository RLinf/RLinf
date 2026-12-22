在已安装昆仑芯驱动和 Docker 的宿主机上，选择基础镜像或模型镜像创建容器：

**基础镜像**

.. code-block:: bash

   docker run -it --network host --shm-size=512g \
      --device=/dev/xpuctrl --device=/dev/xpu{0..7} \
      -v "$PWD":/workspace/RLinf -w /workspace/RLinf \
      hub.kunlunxin.com/public/kunlita/xav-rlinf:v1.9.0 bash

安装环境前，先确认设备可用：

.. code-block:: bash

   xpu-smi
   python -c "import torch; print(torch.cuda.device_count())"

.. model-image

**模型镜像**

.. code-block:: bash

   docker run -it --network host --shm-size=512g \
      --device=/dev/xpuctrl --device=/dev/xpu{0..7} \
      -v "$PWD":/workspace/RLinf -w /workspace/RLinf \
      hub.kunlunxin.com/public/kunlita/xav-rlinf:1.9.0-maniskill-libero-openpi-openvla-gr00t bash

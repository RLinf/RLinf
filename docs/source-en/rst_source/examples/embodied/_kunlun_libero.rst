On a host with the Kunlunxin driver and Docker installed, create a container from either the base image or the model image.

**Base image**

.. code-block:: bash

   docker run -it --network host --shm-size=512g \
      --device=/dev/xpuctrl --device=/dev/xpu{0..7} \
      -v "$PWD":/workspace/RLinf -w /workspace/RLinf \
      hub.kunlunxin.com/public/kunlita/xav-rlinf:v1.9.0 bash

Before setting up the environment, verify that the XPU devices are available.

.. code-block:: bash

   xpu-smi
   python -c "import torch; print(torch.cuda.device_count())"

.. model-image

**Model image**

.. code-block:: bash

   docker run -it --network host --shm-size=512g \
      --device=/dev/xpuctrl --device=/dev/xpu{0..7} \
      -v "$PWD":/workspace/RLinf -w /workspace/RLinf \
      hub.kunlunxin.com/public/kunlita/xav-rlinf:1.9.0-maniskill-libero-openpi-openvla-gr00t bash

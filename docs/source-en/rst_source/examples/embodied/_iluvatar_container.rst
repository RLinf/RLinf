Iluvatar CoreX uses the vendor CoreX PyTorch preinstalled in the official CoreX
PyTorch image. Start the container with the ``iluvatar`` runtime so the driver
libraries and devices are visible inside the container:

.. code-block:: bash

   export COREX_IMAGE=registry.iluvatar.com.cn:10443/release/pytorch:2.10.0-5.0.0_py3.12-corex.5.0.0-ubuntu24.04
   docker run -it --rm --runtime=iluvatar \
      --ipc=host --shm-size=64g --network=host \
      -e IX_VISIBLE_DEVICES=all \
      -v "$PWD":/workspace/RLinf -w /workspace/RLinf \
      "$COREX_IMAGE" bash

Verify device access before installing a model environment:

.. code-block:: bash

   ixsmi
   python -c "import torch; print(torch.cuda.device_count())"

To build an RLinf image with preinstalled model environments from your checkout,
use BuildKit on the host (replace ``embodied-maniskill_libero`` with
``embodied-robotwin`` for RoboTwin SFT):

.. code-block:: bash

   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
      --build-arg PLATFORM=iluvatar \
      --build-arg COREX_VER=5.0.0 \
      --build-arg BUILD_TARGET=embodied-maniskill_libero \
      -t rlinf:embodied-maniskill_libero-corex5.0.0 .

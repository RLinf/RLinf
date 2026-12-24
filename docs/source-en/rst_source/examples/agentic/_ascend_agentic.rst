Install RLinf on an Ascend 910B host with CANN 8.5.0 and NNAL. Adjust the two ``set_env.sh`` paths to match your installation. The ``--no-root`` option skips system package installation.

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git && cd RLinf
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   pip install rlinf-cli
   rlinf install --platform ascend --no-root agentic --venv .venv-ascend

RLinf sets NPU visibility for each worker. These single-node commands use the default HCCL settings. If your cluster restricts network ports, use the HCCL port ranges assigned by your administrator.

.. note::

   This experimental recipe uses the SGLang engine backend on Ascend 910B. The SGLang server backend and Ascend A3 hardware are unverified.

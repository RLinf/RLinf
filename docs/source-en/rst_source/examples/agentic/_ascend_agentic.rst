Install on an Ascend 910B host with CANN 8.5.0 and NNAL configured (adjust the ``set_env.sh`` paths if they differ on your host); ``--no-root`` skips system package installation:

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git && cd RLinf
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   pip install rlinf-cli
   rlinf install --platform ascend --no-root agentic --venv .venv-ascend
   source .venv-ascend/bin/activate

.. note::

   This experimental recipe uses the SGLang engine backend on Ascend 910B. The SGLang server backend and Ascend A3 hardware are unverified.

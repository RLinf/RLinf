Install on an Ascend 910B host with CANN 8.5.0 and NNAL configured. From the repository root, create a dedicated environment; ``--no-root`` skips system package installation:

.. code-block:: bash

   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   bash requirements/install.sh --platform ascend --no-root agentic --venv .venv-ascend
   source .venv-ascend/bin/activate

Replace the CANN and NNAL paths if they differ on your host.

.. note::

   These experimental recipes use the SGLang engine backend. The server backend and A3 hardware have not been validated.

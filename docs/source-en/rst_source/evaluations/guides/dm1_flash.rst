Replay DM1-Flash on PiperX
==========================

Overview
--------

Use RLinf's standalone evaluator to compare a vLLM-Omni OpenPI server with a
direct checkpoint run on the same device. Both use the synthetic PiperX
observation from Dexmal and seed 42. Keep robot control disconnected.

.. grid:: 1 3 3 3
   :gutter: 2

   .. grid-item-card:: Observation
      :text-align: center

      Synthetic PiperX

   .. grid-item-card:: Action chunk
      :text-align: center

      50 × 14

   .. grid-item-card:: Pass criterion
      :text-align: center

      Absolute error ≤ 0.00001

Setup and Run
-------------

For RLinf setup, see :doc:`Installation </rst_source/start/installation>`. Run the following commands from the RLinf checkout.

.. tab-set::

   .. tab-item:: Ascend 950DT
      :sync: ascend

      Use a vLLM-Omni checkout with DM1-Flash support from
      `PR #13195 <https://github.com/vllm-project/vllm-omni/pull/13195>`_.
      On affected Ascend 950DT runtimes, the original vision encoder fails
      with ``aclnnInplaceCopy`` error ``EZ1001``. Use the patched checkout and
      environment described in the
      `NPU recipe <https://github.com/Taoxu-unihannover/vllm-omni/blob/8278dc099c1c94d7365935cffa64be842a2907c5/recipes/Dexmal/DM1-Flash-NPU.md>`_.
      Install NumPy, Pillow and the
      `OpenPI client <https://github.com/Physical-Intelligence/openpi/tree/main/packages/openpi-client>`_
      in the same environment.

      Use the same checkpoint, device and precision for both runs. The reference
      command writes a new file and refuses to overwrite an existing one.

      .. code-block:: bash

         export MODEL="$PWD/dm1-flash"
         hf download Dexmal/DM1-Flash --revision 2a7f293546d01119acc4af112e8034aa9ce34a82 --local-dir "$MODEL"
         export EVAL=toolkits/standalone_eval_scripts/dm1_flash/piperx_eval.py
         python "$EVAL" reference --checkpoint "$MODEL" --device npu:0 --output reference.npy

      In a second terminal, start the server using the recipe above and the
      same absolute model path. Once the server is ready, return to the first terminal.

      .. code-block:: bash

         python "$EVAL" replay --checkpoint "$MODEL" --reference reference.npy \
           --endpoint ws://127.0.0.1:8000/v1/realtime/robot/openpi

   .. tab-item:: CPU

      If you already have a server response saved as a float32 NumPy array,
      compare it with the reference using only NumPy. This checks the targets
      without opening a connection or checking server capabilities.

      .. code-block:: bash

         python toolkits/standalone_eval_scripts/dm1_flash/piperx_eval.py compare --reference reference.npy --actions served.npy

Check the results
-----------------

The evaluator reads the head, left wrist and right wrist RGB images in that
order. Each arm supplies six joint angles in radians and a gripper opening in
metres, left arm first. The server must advertise only Non-Thinking mode
and reject Thinking requests without returning actions.

Each of two replays must match the reference and the other replay within
an absolute tolerance of 0.00001. The evaluator checks all 700 values in
the 50 × 14 array of absolute tool centre point targets. Each arm contributes
a position in metres, a rotation vector in radians and a gripper opening
from 0 to 0.07 metres. A mismatch reports the step, arm and field.

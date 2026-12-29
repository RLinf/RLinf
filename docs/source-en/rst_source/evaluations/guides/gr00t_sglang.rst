Evaluate GR00T N1.5 with SGLang
=======================================

Overview
----------------

Evaluate GR00T N1.5 on LIBERO-Spatial with SGLang or Hugging Face. Each configuration runs 50 trials per task.

**Prerequisites:** Install ``rlinf-cli`` as described in :doc:`Installation </rst_source/start/installation>`. Run the commands from the RLinf repository root. Download the checkpoint once for both backends.

Setup and Run
----------------

.. tab-set::

   .. tab-item:: SGLang

      RLinf installs ``FxxxxU/sglang`` at ``cf565faf`` in editable mode. The next two Git commands fast-forward that checkout to ``205811f9``, which adds the GR00T N1.5 pipeline and PPO rollout support.

      **1. Install**

      .. code-block:: bash

         rlinf install embodied --engine sglang --env libero --venv .venv-sglang && source .venv-sglang/bin/activate
         git -C .venv-sglang/sglang-cosmos3 fetch --no-tags https://github.com/chenchaoxu7575/sglang.git 205811f97120a7fb6a201a586fd0db4d1de514d0
         git -C .venv-sglang/sglang-cosmos3 merge --ff-only FETCH_HEAD

      **2. Download the checkpoint**

      .. code-block:: bash

         hf download RLinf/RLinf-Gr00t-SFT-Spatial --local-dir ./assets/gr00t-spatial

      **3. Run evaluation**

      .. code-block:: bash

         rlinf eval libero_spatial_gr00t_eval_sglang --venv .venv-sglang \
           rollout.model.model_path="$PWD/assets/gr00t-spatial"

   .. tab-item:: Hugging Face

      Use the GR00T N1.5 training environment for the Hugging Face baseline.

      **1. Install**

      .. code-block:: bash

         rlinf install embodied --model gr00t --env maniskill_libero && source .venv/bin/activate

      **2. Download the checkpoint**

      .. code-block:: bash

         hf download RLinf/RLinf-Gr00t-SFT-Spatial --local-dir ./assets/gr00t-spatial

      **3. Run evaluation**

      .. code-block:: bash

         rlinf eval libero_spatial_gr00t_eval_hf --venv .venv \
           rollout.model.model_path="$PWD/assets/gr00t-spatial"

To evaluate a PPO checkpoint, keep ``rollout.model.model_path`` pointed at the base model. Append ``runner.ckpt_path=/path/to/checkpoints/global_step_N/actor/model_state_dict/full_weights.pt`` to both commands, using the same weights file.

Compare the final ``success_once`` values from both runs. For PPO training, see :doc:`GR00T <../../examples/embodied/gr00t>`.

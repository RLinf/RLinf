Qwen3.5 Embodied Planner (InSync)
=================================

Train the Qwen3.5-4B planner of `InSync <https://arxiv.org/abs/2612.04415>`__ on EB-ALFRED with single-turn :doc:`GRPO </rst_source/reference/algorithms/grpo>` using FSDP2 and SGLang. The reward comes from InSync's environment pool: it executes the generated plan in AI2-THOR and returns ``R = S - λV``, task success minus λ times the inconsistencies flagged by its world-state verifier.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen3.5-4B (InSync SFT)

   .. grid-item-card:: Algorithm
      :text-align: center

      GRPO (FSDP2 + SGLang)

   .. grid-item-card:: Task
      :text-align: center

      Embodied planning (EB-ALFRED)

   .. grid-item-card:: Hardware
      :text-align: center

      Single node (4–8 GPUs) + CPU environment pool

| **What you'll do:** install the agentic stack → start InSync's environment pool → render training prompts → launch ``run_main_grpo_vqa.sh`` with the ``insync`` reward.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · ``sglang == 0.5.12.post1`` and ``transformers == 5.6.1``, both installed by the agentic stack.

In single-turn mode the planner writes one complete plan for one rendered state and receives one reward, the same shape as visual question answering. InSync's paper trains multi-turn, with replanning after execution feedback and a turn-level advantage, so results of this recipe are not comparable to the paper's.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``install.sh`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.

Run all steps in one shell: steps 3 and 4 switch to InSync's environment, and step 5 switches back to RLinf's.

.. tab-set::

   .. tab-item:: Qwen3.5-4B (EB-ALFRED)

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --no-apex && source .venv/bin/activate
         export RLINF=$PWD

      **2. Download**

      Download InSync's SFT planner and RL data:

      .. code-block:: bash

         export D=$RLINF/ebalfred-insync-data
         hf download insync-robotics/ebalfred-qwen35-sft --local-dir $RLINF/ebalfred-qwen35-sft
         hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $D

      **3. Start the environment pool**

      The pool runs in InSync's ``embench`` environment and needs only CPUs and an X server. Set it up with the Setup section of `InSync's EmbodiedBench README <https://github.com/InSync-robotics/InSync/tree/main/embodiedbench>`__ and the Data section of its TRAINING.md, which also writes the ALFRED-train split the pool reads. Then start the pool in the background from InSync's ``embodiedbench/`` directory. ``--lam`` is λ in ``R = S - λV``, and ``--workers`` is the number of AI2-THOR simulators:

      .. code-block:: bash

         DISPLAY=:1 nohup python -m insync_eb.pool --buffer $D/buffer.jsonl --frames ./frames \
             --workers 16 --session-workers 0 --displays 1.0 --lam 0.5 --port 18765 > pool.log 2>&1 &
         curl localhost:18765/health

      **4. Render training prompts**

      In the same environment and directory, render start frames into the parquet layout of RLinf's VLM dataset; ``--start`` and ``--count`` select a range of buffer states:

      .. code-block:: bash

         python $RLINF/examples/reasoning/prepare_insync_data.py \
             --buffer $D/buffer.jsonl --out $RLINF/insync_train.parquet

      **5. Launch**

      Launch single-node training with ``examples/reasoning/config/vqa/qwen3.5-4b-grpo-fsdp-insync.yaml`` (rollout, actor, and reward are collocated on all GPUs):

      .. code-block:: bash

         cd $RLINF && source .venv/bin/activate
         bash examples/reasoning/run_main_grpo_vqa.sh qwen3.5-4b-grpo-fsdp-insync \
           rollout.model.model_path=$RLINF/ebalfred-qwen35-sft \
           data.train_data_paths="[\"$RLINF/insync_train.parquet\"]" \
           data.val_data_paths="[\"$RLINF/insync_train.parquet\"]"

.. dropdown:: Dataset format & advanced configuration (optional)

   Each row holds ``prompt`` (``<image>`` plus EmbodiedBench's planner prompt), ``images`` (the start frame as PNG bytes), and ``answer`` (the buffer state index that the reward sends to the pool's ``/score``).

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - Option
        - Purpose
      * - ``reward.pool_url`` / ``reward.max_workers``
        - Pool address and concurrent ``/score`` requests. A failed request is retried with back-off (``reward.retries``, default 8); if every attempt fails, the training step stops with an error.
      * - ``data.apply_chat_template_kwargs.enable_thinking``
        - ``False``: the SFT planner was trained with thinking off.
      * - ``actor.fsdp_config.use_liger_kernel``
        - ``False``: Liger kernels do not cover Qwen3.5.
      * - ``runner.val_check_interval``
        - ``-1``: validation would score through the same pool.

   Each step sends ``rollout_batch_size × group_size`` plans to the pool; scale ``--workers`` with it. Training runs much faster with ``uv pip install flash-linear-attention``, which provides kernels for Qwen3.5's linear-attention layers.

Visualization and Results
-------------------------

Watch training progress with ``tensorboard --logdir ./logs --port 6006``; see :doc:`Training metrics </rst_source/reference/metrics>` for metric definitions.

From the SFT checkpoint, 10 steps of 8 prompts × 8 samples on 4 GPUs ran end to end. In 54 of the 80 groups, the 8 samples did not all receive the same reward. Each step draws new states, so the step mean reward follows the batch's difficulty:

.. list-table::
   :header-rows: 1

   * - Step
     - 0
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 7
     - 8
     - 9
   * - Mean reward
     - 0.45
     - 0.31
     - −0.08
     - −0.13
     - −0.14
     - 0.36
     - 0.13
     - 0.54
     - 0.63
     - 0.74

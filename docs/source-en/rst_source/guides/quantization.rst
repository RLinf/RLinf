Train π₀.₅ with QAT on CALVIN
========================================

Quantizing OpenPI π₀.₅ to NVFP4 can change the actions the model predicts.
During quantization-aware training (QAT), the model predicts actions in NVFP4
and uses feedback from the environment to adapt to quantization error.

Fine-tune the model in CALVIN scene D, then measure how many subtasks the
robot completes in a row. Each sequence contains five subtasks and ends
at the first failure.

Set Up CALVIN and Download the Model
------------------------------------

This example uses eight NVIDIA GPUs on one node. NVFP4 requires SM100,
SM103, SM120, or SM121.

Follow the :ref:`CALVIN installation instructions <calvin-installation>` to
set up and activate the OpenPI environment. Run all commands from the root
of the RLinf repository.

Install RLinf from source, install FlashInfer, and download the π₀.₅
checkpoint from supervised fine-tuning (SFT).

.. code-block:: bash

   uv pip install --no-deps -e .
   uv pip install 'flashinfer-python==0.7.1'

   hf download RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT \
     --revision ffe18938a37d3855c9ff50d6220d39bcd6434f15 \
     --local-dir "$PWD/models/calvin-pi05"

Fine-Tune π₀.₅ in Scene D
--------------------------

Use the same SFT checkpoint for training and rollout. This command runs
200 PPO iterations with eight rollout passes over 64 environments per
iteration. RLinf saves a checkpoint every 100 iterations.

.. code-block:: bash

   SFT_DIR="$PWD/models/calvin-pi05"
   rlinf train calvin_d_d_ppo_openpi_pi05_qat \
     actor.model.model_path="$SFT_DIR" \
     runner.max_epochs=200 \
     runner.logger.log_path="$PWD/results" \
     runner.logger.experiment_name=calvin_qat

Evaluate Five-Task Sequences
----------------------------

Set ``--pretrained_path`` to the checkpoint directory from iteration 200.
Point ``--norm_stats_path`` to ``norm_stats.json`` in the original SFT directory.
The evaluator quantizes the floating-point weights to NVFP4 at load time.

The evaluator uses the selected precision's built-in recipe by default.
If you changed ``qat.targets`` during training, pass the same patterns to
``--quantization_targets`` for each quantized run. Separate the patterns
with spaces and quote any wildcards.

.. code-block:: bash

   SFT_DIR="$PWD/models/calvin-pi05"
   QAT_DIR="$PWD/results/calvin_qat/checkpoints/global_step_200"
   NORM="$SFT_DIR/InternRobotics/InternData-Calvin_ABC/norm_stats.json"

   python -m toolkits.standalone_eval_scripts.openpi.calvin_eval \
     --config_name pi05_calvin \
     --pretrained_path "$QAT_DIR" \
     --norm_stats_path "$NORM" \
     --inference_precision nvfp4 \
     --exp_name calvin_qat \
     --num_save_videos 0

The script evaluates 1,000 sequences by default, with up to 480 steps per
subtask. With the CALVIN configuration, ``rlinf eval`` gives all five
subtasks a total of 480 steps. Use the script for all BF16, PTQ, and QAT runs
to keep the step budget consistent.

Look for these two metrics at the end of ``logs/calvin_qat.log``.

The sample below comes from a separate evaluation of a checkpoint
trained for 200 iterations on 16 GPUs across two nodes,
with four rollout passes over 128 environments per iteration.

.. code-block:: text

   results/avg_num_subtasks: 4.64
   results/avg_success_len_5: 0.841

The robot completed an average of 4.64 subtasks per sequence in this run.
It completed all five subtasks in 841 of the 1,000 sequences, for a
full-sequence success rate of 84.1%.

.. dropdown:: Compare Post-Training Quantization of SFT and RL Checkpoints

   For a post-training quantization (PTQ) baseline, run the same evaluator
   on the original SFT checkpoint. It finds the same normalization statistics
   in the SFT directory.

   .. code-block:: bash

      python -m toolkits.standalone_eval_scripts.openpi.calvin_eval \
        --config_name pi05_calvin \
        --pretrained_path "$PWD/models/calvin-pi05" \
        --inference_precision nvfp4 \
        --exp_name calvin_ptq \
        --num_save_videos 0

   To measure PTQ after BF16 reinforcement learning, download RLinf's
   `Flow-SDE checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE>`_.
   Use the original SFT normalization statistics for this evaluation too.

   .. code-block:: bash

      SFT_DIR="$PWD/models/calvin-pi05"
      RL_DIR="$PWD/models/calvin-pi05-rl"
      NORM="$SFT_DIR/InternRobotics/InternData-Calvin_ABC/norm_stats.json"

      hf download RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE model.safetensors \
        --revision 712bd3da6f8a92be8004ccf53078af70cc945bc7 \
        --local-dir "$RL_DIR"

      python -m toolkits.standalone_eval_scripts.openpi.calvin_eval \
        --config_name pi05_calvin \
        --pretrained_path "$RL_DIR" \
        --norm_stats_path "$NORM" \
        --inference_precision nvfp4 \
        --exp_name calvin_rl_ptq \
        --num_save_videos 0

   The two PTQ runs write to ``logs/calvin_ptq.log`` and ``logs/calvin_rl_ptq.log``.
   For a BF16 baseline on the same RLinf backend, set ``--inference_precision bf16``
   and choose a different ``--exp_name``. Omitting the precision selects the
   original OpenPI backend.

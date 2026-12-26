OpenPI π₀.₅ Evaluation
======================

Overview
--------

Evaluate OpenPI π₀.₅ on LIBERO with RLinf's SGLang embodied backend. The evaluation script runs LIBERO and starts the SGLang server in the same virtual environment. RLinf sends a separate MessagePack request for each environment and applies the returned actions to the simulation.

.. grid:: 2 2 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      | LIBERO-10
      | (``libero``)

   .. grid-item-card:: Models
      :text-align: center

      | OpenPI π₀.₅
      | (SGLang backend)

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: Related Training
      :text-align: center

      :doc:`OpenPI SFT <../../examples/embodied/sft_openpi>`

Setup and Run
-------------

The ``--engine sglang --env libero`` options install LIBERO and SGLang 0.5.19 with the ``diffusion`` extra. The installer pins PyTorch 2.13.0 and selects the CUDA 12 or CUDA 13 PyTorch wheel for your driver. See :doc:`Installation <../../start/installation>` for environment requirements.

Prepare your trained OpenPI π₀.₅ LIBERO checkpoint. Evaluation needs ``model.safetensors`` in the OpenPI PyTorch format and the normalization statistics used during training. By default, RLinf reads ``physical-intelligence/libero/norm_stats.json`` in the checkpoint directory. If you have a ``full_weights.pt`` file, follow **Export Training Weights** below.

RLinf uses the `PaliGemma tokenizer <https://huggingface.co/google/paligemma-3b-pt-224>`__ to encode LIBERO task instructions as token IDs for OpenPI π₀.₅. Online evaluation requires access to the model on Hugging Face. For offline evaluation, see **Load the Tokenizer Offline**.

.. warning::

   The default 500 parallel environments need about 1 TiB of host RAM. On smaller hosts, reduce the environment count and increase the steps per rollout epoch to cover all 500 initial states. See :ref:`LIBERO evaluation configuration <libero-eval-config>`.

.. tab-set::

   .. tab-item:: LIBERO

      **1. Install**

      Install LIBERO and SGLang from the RLinf repository root.

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install embodied --engine sglang --env libero

      **2. Evaluate LIBERO-10**

      Launch with the bundled SGLang configuration. The command assumes your checkpoint is in ``pi05_libero_checkpoint`` at the repository root. If it lives elsewhere, update ``rollout.model.model_path``.

      .. code-block:: bash

         export RLINF_SGLANG_PIPELINE_CONFIG="$PWD/evaluations/libero/pi05_sglang_pipeline.json"
         rlinf eval libero_10_openpi_pi05_eval_sglang \
             rollout.model.model_path="$PWD/pi05_libero_checkpoint"

The default config is ``evaluations/libero/libero_10_openpi_pi05_eval_sglang.yaml``. With the default server settings, RLinf starts one SGLang server on each GPU selected for rollout.

The default run covers all 500 LIBERO-10 initial states. Each episode runs for up to 520 steps.

.. dropdown:: Export Training Weights

   Export the ``full_weights.pt`` saved by RLinf to ``pi05_libero_checkpoint``. The reference checkpoint must match the training model's architecture and use OpenPI PyTorch weight keys starting with ``paligemma_with_expert.``. Replace the input paths with your trained weights, the reference directory, and the ``norm_stats.json`` used during training.

   .. code-block:: bash

      .venv/bin/python -m rlinf.utils.ckpt_convertor.openpi.convert --mode openpi_to_openpi_pytorch \
          --input-model ./rl_checkpoint/actor/model_state_dict/full_weights.pt \
          --reference-model ./pi05_openpi_pytorch_reference \
          --input-norm-stats ./norm_stats.json \
          --output-model "$PWD/pi05_libero_checkpoint" \
          --output-norm-stats "$PWD/pi05_libero_checkpoint/physical-intelligence/libero/norm_stats.json"

.. dropdown:: Load the Tokenizer Offline

   Download the tokenizer files on a machine with Hugging Face access. Copy ``paligemma-3b-pt-224`` to the root of the RLinf checkout on the evaluation machine.

   .. code-block:: bash

      hf download google/paligemma-3b-pt-224 \
          config.json tokenizer.model tokenizer.json tokenizer_config.json \
          special_tokens_map.json added_tokens.json \
          --local-dir ./paligemma-3b-pt-224

   RLinf and SGLang load the tokenizer separately. Copy the bundled SGLang config and set ``tokenizer_name`` in the copy to the absolute path of the local tokenizer directory.

   .. code-block:: bash

      cp evaluations/libero/pi05_sglang_pipeline.json ./pi05_sglang_pipeline.local.json

   After editing the copy, run the command below. It points SGLang at the edited JSON and RLinf at the tokenizer file inside the directory you downloaded.

   .. code-block:: bash

      export RLINF_SGLANG_PIPELINE_CONFIG="$PWD/pi05_sglang_pipeline.local.json"
      rlinf eval libero_10_openpi_pi05_eval_sglang \
          rollout.model.model_path="$PWD/pi05_libero_checkpoint" \
          rollout.model.openpi_data.tokenizer_path="$PWD/paligemma-3b-pt-224/tokenizer.model"

.. dropdown:: Key Configuration and Evaluation Coverage

   .. list-table::
      :header-rows: 1
      :widths: 42 58

      * - Field
        - Purpose
      * - ``RLINF_SGLANG_PIPELINE_CONFIG``
        - Absolute path to the bundled SGLang JSON or your offline copy.
      * - ``rollout.model.model_path``
        - Checkpoint directory containing ``model.safetensors``.
      * - ``rollout.model.openpi_data.norm_stats_path``
        - Path to the quantile statistics used to normalize observations and denormalize actions. Defaults to the file in the checkpoint directory.
      * - ``rollout.model.openpi.action_horizon``
        - Actions predicted per request, 10 by default. Match this to ``action_horizon`` in the SGLang JSON.
      * - ``rollout.model.num_action_chunks``
        - Number of predicted action steps LIBERO executes per request, the first 5 by default. The step limit per rollout epoch must be divisible by this value.
      * - ``cluster.component_placement``
        - Selects the GPUs used by the environment and rollout workers. Use a contiguous GPU range for rollout.
      * - ``rollout.sglang.server.tp_size``
        - Tensor parallel size per server. With other parallel dimensions at their defaults, this sets the number of GPUs per server.
      * - ``rollout.sglang.server.sp_degree``
        - Sequence parallel size. Keep it at ``1`` for tensor-only parallelism.
      * - ``env.eval.total_num_envs``
        - Number of parallel environments, 500 by default. With the default pipeline settings, the environment count must be a multiple of the number of environment workers. If you use fewer environments, increase ``env.eval.max_steps_per_rollout_epoch`` to cover all initial states. See :ref:`LIBERO evaluation configuration <libero-eval-config>`.

Results and Troubleshooting
---------------------------

Evaluation logs go to ``logs/<timestamp>-<config>/eval_embodiment.log`` and report SGLang startup, port readiness, and per-episode results. See :doc:`Logs and Results <../reference/results>`.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Symptom
     - Fix
   * - Environment count fails validation on eight GPUs
     - With ``env,rollout`` set to ``0-7`` in ``cluster.component_placement``, the environment count must be a multiple of eight. Set ``env.eval.total_num_envs`` to ``128`` and ``env.eval.max_steps_per_rollout_epoch`` to ``2080``. With automatic resets enabled by default, these settings cover all 500 initial states.
   * - SGLang cannot find its pipeline config
     - Check that ``RLINF_SGLANG_PIPELINE_CONFIG`` points to an absolute path the evaluation process can read.
   * - Tokenizer access or file error
     - For online evaluation, check PaliGemma access and Hugging Face authentication. For offline evaluation, check the SGLang tokenizer directory and RLinf's tokenizer file path.
   * - Normalization statistics are missing
     - Check for ``physical-intelligence/libero/norm_stats.json`` in the model directory. By default, RLinf saves RL checkpoints without normalization statistics. To evaluate one of these checkpoints, set ``rollout.model.openpi_data.norm_stats_path`` to the ``norm_stats.json`` used during training.
   * - Local HTTP requests use a proxy
     - Add the SGLang server hostname or IP assigned to the rollout worker in the evaluation log to ``NO_PROXY``.

Multi-Turn Visual Agent Training (Qwen3.5)
==========================================

Train Qwen3.5 or Qwen3.8 visual agents that receive new images across turns. Multi-turn image alignment keeps the processed images and their positions identical between SGLang rollout and Megatron-Bridge training.

Prerequisites
-------------

Confirm that your hardware, model, and software stack match the requirements below.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Item
     - Details
   * - **Supported setup**
     - Local dense Qwen3.5 / Qwen3.8 checkpoints with the default SGLang rollout worker and Megatron-Bridge training (supports pipeline parallelism PP and context parallelism CP).
   * - **Not supported**
     - Video or audio inputs, FSDP training, ``session_server.enable: true``, or dedicated ``inference`` / ``actor_inference`` / ``critic_inference`` deployments.
   * - **Hardware**
     - Multi-GPU nodes with 80 GB+ GPUs for Megatron-Bridge Actor and Critic training (2× or 8× 80 GB GPUs for the full verification script; 1 GPU with 24 GB+ memory is sufficient for rollout-only verification).
   * - **Requirements**
     - Python 3.12 ``agentic`` environment with SGLang ``0.5.12.post1`` or newer (the default SGLang build in :doc:`version`), Megatron Core 0.18.x, Megatron-Bridge 0.5.0 (:doc:`../extending/mbridge`), and ``fla-core`` (installed by ``requirements/install.sh agentic``).

.. dropdown:: Install the Agentic Environment

   From the repository root, create the Python 3.12 ``agentic`` environment (see :doc:`../start/installation` for mirror and installer flags; Megatron-Bridge requires Python 3.12, so do not use the Python 3.11 reasoning image):

   .. code-block:: bash

      bash requirements/install.sh agentic && source .venv/bin/activate

Step 1: Verify Your Setup
-------------------------

Download ``Qwen/Qwen3.5-4B`` and run the built-in verification script (2 GPUs by default) to confirm your environment before starting full training:

.. code-block:: bash

   hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B
   bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B

The check passes when both rollout turns print ``passed`` and the Actor and Critic JSON summaries print finite ``loss``, positive ``grad_norm``, and positive ``changed`` parameter counts.

.. dropdown:: View Expected Output on 2×A100 80 GB

   .. code-block:: json

      {"role": "actor", "ranks": [{"rank": 0, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 294976}, {"rank": 1, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 272955}]}
      {"role": "critic", "ranks": [{"rank": 0, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}, {"rank": 1, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}]}

.. dropdown:: Run on 1 GPU or 8 GPUs

   Override GPU selection with ``cluster.component_placement.actor`` (default 2 GPUs, or all visible GPUs when 1 or 8 are exposed):

   - **1 GPU** (rollout-only): skips the 2-GPU tensor-parallel Megatron update and verifies two-turn image alignment only (passes when logs print ``Turn 2 passed``).
   - **8 GPUs** (``0-7``): runs the full Actor and Critic update check with ``TP=2, DP=4``.

   .. code-block:: bash

      # 1-GPU rollout-only image span check
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0

      # 8-GPU (TP=2, DP=4) full check
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0-7

Step 2: Configure Training
--------------------------

Multi-turn image alignment is off by default. Enable ``rollout.sglang.align_multimodal_inputs: true`` together with dynamic rollout batching and Megatron-Bridge in your training YAML:

.. code-block:: yaml

   agentloop:
     is_dynamic_rollout_batch: true
   rollout:
     model:
       model_path: ./Qwen3.5-4B
     sglang:
       align_multimodal_inputs: true
   actor:
     training_backend: megatron
     megatron:
       mbridge: true
       use_hf_ckpt: true
       ckpt_convertor:
         hf_model_path: ${rollout.model.model_path}

``model_type`` is auto-detected from the checkpoint's ``config.json`` for both Qwen3.5 and Qwen3.8, so you do not need to set it in ``rollout``, ``actor``, or ``critic``.

.. dropdown:: Optional: Train a Critic

   When ``critic.use_critic_model: true``, configure ``critic`` with Megatron-Bridge as well:

   .. code-block:: yaml

      critic:
        use_critic_model: true
        training_backend: megatron
        megatron:
          mbridge: true
          use_hf_ckpt: true
          ckpt_convertor:
            hf_model_path: ${rollout.model.model_path}

.. dropdown:: Optional: Reuse Rollout Logprobs

   Training recomputes logprobs by default (``algorithm.recompute_logprobs: true``). To reuse SGLang rollout logprobs directly, set:

   .. code-block:: yaml

      algorithm:
        recompute_logprobs: false
      rollout:
        return_logprobs: true

.. note::

   Processed images and their positions match across SGLang and Megatron-Bridge; small numerical logprob differences between inference and training kernels remain normal.

Step 3: Connect Your Visual Agent
---------------------------------

Follow :ref:`multi-turn-visual-agents` to write a multi-turn visual loop that appends images per turn, forwards image kwargs during rollout, and scores each episode.

.. warning::

   Megatron-Bridge training rejects special vision tokens (``<|image_pad|>``, ``<|video_pad|>``, or stray ``<|vision_start|>``) that appear in plain text outside real images. When implementing your agent (:ref:`multi-turn-visual-agents`), filter these tokens from environment text or suppress them in per-call SGLang ``sampling_params``.

Troubleshooting
---------------

Resolve common setup errors and runtime mismatches below:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Error
     - Fix
   * - ``non-empty image_spans and matching image_data``
     - Pass image spans only when images exist and lengths match, or follow :ref:`multi-turn-visual-agents`.
   * - ``SGLang image patch width ... differs``
     - Use the same checkpoint path as ``rollout.model.model_path`` in your agent, without overriding image size settings separately from SGLang.
   * - ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` conflict
     - Unset any custom value of this variable so RLinf can register its processor automatically.
   * - ``Found literal visual special token(s) outside real image spans``
     - Filter ``<|image_pad|>``, ``<|video_pad|>``, and stray ``<|vision_start|>`` out of environment text or suppress them in per-call SGLang ``sampling_params`` when implementing your agent (:ref:`multi-turn-visual-agents`).

Related Guides
--------------

- :doc:`../extending/new_agent` for custom multi-turn visual agents (:ref:`multi-turn-visual-agents`).
- :doc:`../extending/mbridge` for Megatron-Bridge installation, checkpoint loading, and troubleshooting.
- :doc:`5D` for Megatron tensor, pipeline, and context parallelism settings.
- :doc:`agentic_config` for agentic training YAML config keys.
- :doc:`version` for SGLang and vLLM version compatibility.

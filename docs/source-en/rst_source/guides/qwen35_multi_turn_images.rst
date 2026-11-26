Multi-Turn Visual Agent Training (Qwen3.5)
==========================================

Enable multi-turn image alignment when training Qwen3.5 visual agents that receive images across turns. It ensures SGLang rollout and Megatron-Bridge training use identical preprocessed images and visual token boundaries so image placeholder tokens emitted as plain text in model responses do not corrupt earlier turns.

Scope and Environment
---------------------

Confirm that your hardware, model, and software stack match the requirements below.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Item
     - Details
   * - **Supported setup**
     - Local dense Qwen3.5 checkpoints with the default SGLang rollout worker and Megatron-Bridge training (supports pipeline parallelism PP and context parallelism CP).
   * - **Not supported**
     - Video or audio inputs, FSDP training, ``session_server.enable: true``, or dedicated ``inference`` / ``actor_inference`` / ``critic_inference`` deployments.
   * - **Hardware**
     - At least 1 GPU (24 GB+ GPU memory) for the rollout-only verification, or 2× or 8× 80 GB GPUs for the full Actor and Critic training update verification.
   * - **Requirements**
     - Python 3.12 ``agentic`` environment with SGLang ``0.5.12.post1`` or newer (the default SGLang build in :doc:`version`), Megatron Core 0.18.x, Megatron-Bridge 0.5.0 (:doc:`../extending/mbridge`), and ``fla-core`` (installed by ``requirements/install.sh agentic``).

.. dropdown:: Install the agentic environment

   From the repository root, create the Python 3.12 ``agentic`` environment (see :doc:`../start/installation` for mirror and installer flags; Megatron-Bridge requires Python 3.12 rather than the Python 3.11 reasoning image):

   .. code-block:: bash

      bash requirements/install.sh agentic --sglang 0.5.12.post1 && source .venv/bin/activate

Configure Training
------------------

Multi-turn image alignment is off by default. Enable ``rollout.sglang.align_multimodal_inputs: true`` together with dynamic rollout batching and Megatron-Bridge in your training YAML:

.. code-block:: yaml

   agentloop:
     is_dynamic_rollout_batch: true
   session_server:
     enable: false
   rollout:
     model:
       model_type: qwen3_5
       model_path: ./Qwen3.5-4B
     sglang:
       align_multimodal_inputs: true
   actor:
     training_backend: megatron
     model:
       model_type: qwen3_5
     megatron:
       mbridge: true
       use_hf_ckpt: true
       ckpt_convertor:
         hf_model_path: ${rollout.model.model_path}

To build a matching multi-turn visual agent, implement multi-turn rollout and image-span tracking as shown in :ref:`multi-turn-visual-agents`.

.. dropdown:: Optional: Train a Critic

   When ``critic.use_critic_model: true``, configure ``critic`` with Megatron-Bridge as well:

   .. code-block:: yaml

      critic:
        use_critic_model: true
        training_backend: megatron
        model:
          model_type: qwen3_5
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

Quick Verification
------------------

Download ``Qwen/Qwen3.5-4B`` and run the built-in verification script (2 GPUs by default) to check two-turn span alignment and a single Actor and Critic optimizer step using synthetic images (independent of your custom training YAML):

.. code-block:: bash

   hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B
   bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B

The check passes when both rollout turns print ``passed`` and the printed JSON summaries for Actor and Critic show finite ``loss``, positive ``grad_norm``, and positive ``changed`` parameter counts.

.. dropdown:: View Expected Output on 2×A100 80 GB

   .. code-block:: json

      {"role": "actor", "ranks": [{"rank": 0, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 294976}, {"rank": 1, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 272955}]}
      {"role": "critic", "ranks": [{"rank": 0, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}, {"rank": 1, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}]}

.. dropdown:: 1-GPU Rollout-Only and 8-GPU Checks

   Override GPU selection with ``cluster.component_placement.actor``. Without an override, the script uses GPUs ``0-1`` when all host GPUs are visible; under restricted GPU visibility, it runs on all exposed GPUs when 1, 2, or 8 are visible (including non-contiguous indices) and selects the first 2 when 3–7 are visible:

   - **1 GPU** (rollout-only): skips the 2-GPU tensor-parallel Megatron update and verifies two-turn image alignment only (passes when logs print ``Turn 2 passed``).
   - **8 GPUs** (``0-7``): runs the full Actor and Critic update check with ``TP=2, DP=4``.

   .. code-block:: bash

      # 1-GPU rollout-only image span check
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0

      # 8-GPU (TP=2, DP=4) full check
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0-7

Troubleshooting
---------------

Resolve configuration mismatches and environment conflicts with the fixes below:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Error
     - Fix
   * - ``non-empty image_spans and matching image_data``
     - Pass image spans only when images exist and lengths match, or use the turn-state helper in :ref:`multi-turn-visual-agents`.
   * - ``SGLang image patch width ... differs``
     - Ensure the agent uses the same checkpoint path as ``rollout.model.model_path`` and does not override image size settings differently from SGLang.
   * - ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` conflict
     - Unset any custom value of this variable so RLinf can register its processor automatically.

How It Works
------------

Multi-turn image alignment coordinates the agent, rollout, and Megatron-Bridge training in three steps:

1. **Agent pre-expansion**: Before each generation call, the agent preprocesses new images with the same settings as SGLang, inserts exact ``<|image_pad|>`` counts, and records the image spans.
2. **Span-isolated SGLang rollout**: SGLang encodes real images only inside the marked image spans and keeps image placeholder tokens emitted in generated text as ordinary text tokens.
3. **Mask-aware Megatron-Bridge forward**: Training keeps the full token sequence and native PP/CP layout intact while inserting vision features into the token embeddings and computing M-RoPE indices only for real image tokens.

.. dropdown:: Cross-Backend Logprob Differences

   Alignment guarantees identical processed images and image spans across SGLang and Megatron-Bridge; small numerical logprob differences across inference and training kernels remain normal.

Related Guides
--------------

- :doc:`../extending/new_agent` for custom multi-turn visual agents (:ref:`multi-turn-visual-agents`).
- :doc:`../extending/mbridge` for Megatron-Bridge installation, checkpoint loading, and troubleshooting.
- :doc:`5D` for Megatron tensor, pipeline, and context parallelism settings.
- :doc:`agentic_config` for agentic training YAML config keys.
- :doc:`version` for SGLang and vLLM version compatibility.

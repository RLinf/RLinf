Train with FP8 Projections on Ascend 950
=======================================================

Use FP8 for selected linear operations in an FSDP actor. The feature is off by default. It keeps the original parameter and checkpoint formats, so rollout workers can load the same weights.

Start from a Working BF16 Run
-----------------------------

Install versions of ``torchao`` and ``torchao-ascend`` that match your PyTorch and CANN environment. Use Adam or AdamW with FP32 optimizer state. For FSDP1, set ``use_orig_params: true``. Disable CPU offload, AMP autocast, gradient scaling, Liger kernels and PEFT LoRA.

Add this block under ``actor.fsdp_config``:

.. code-block:: yaml

   low_precision:
     enabled: true
     recipe: mxfp8

For a complete example, see ``examples/sft/config/qwen2_5_vl_sft_vlm_low_precision.yaml``. The other recipes are ``mxfp8_hybrid`` and ``hifp8``.

Check Which Layers Use FP8
--------------------------

The actor logs the number of selected projections and the reasons it skipped others. A layer’s input and output dimensions must be multiples of 64.

Training stops if no layer qualifies.

Adjust the Selection
---------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option under ``low_precision``
     - Effect
   * - ``include``
     - Match module names with shell patterns. An empty list selects all eligible layers.
   * - ``exclude``
     - Skip matching modules. Output heads and vision towers remain excluded even if explicitly included.
   * - ``module_preset``
     - For Cosmos3 Nano or Edge, use ``cosmos3_generation`` or ``cosmos3_generation_attention`` for attention only. Keep context parallelism at 1.
   * - ``apply_to_nft_reference_model``
     - NFT uses the same recipe for the cached reference model by default. Set this to ``false`` to keep its original precision.

Compare Two Qwen SFT Runs
---------------------------

Follow :doc:`../examples/embodied/sft_vlm` to prepare Qwen2.5-VL and Robo2VLM.
In the FP8 example, set these paths before launching training:

- ``actor.model.model_path`` points to the model directory.
- ``data.train_data_paths`` points to the training data.
- ``data.val_data_paths`` points to the evaluation data.

.. code-block:: bash

   rlinf train examples/sft/config/qwen2_5_vl_sft_vlm_low_precision.yaml

For the BF16 baseline, set ``low_precision.enabled`` to ``false`` and change ``runner.experiment_name`` to keep separate logs.
Keep the seed, batch size and number of devices fixed. Compare loss, evaluation accuracy and step time after warmup.

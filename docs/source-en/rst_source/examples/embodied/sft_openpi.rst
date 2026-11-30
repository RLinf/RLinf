OpenPI SFT
==========

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ vision-language-action models.

This guide covers **full-parameter SFT** for π₀ / π₀.₅ in RLinf using ``model_type: openpi``—RLinf's native PyTorch implementation numerically aligned with the official OpenPI JAX reference—for direct deployment or RL cold start. For RL, visual short memory, end-to-end real-robot guides, or checkpoint conversion, see :doc:`OpenPI <openpi_index>`.

Quickstart
----------

.. include:: _setup_common.rst

1. Install
~~~~~~~~~~

``--model openpi`` installs the official OpenPI runtime (transforms and data pipeline) alongside RLinf's native PyTorch network. Pick the command for your target suite:

.. tab-set::

   .. tab-item:: LIBERO / Real-World / Custom
      :sync: openpi-sft-libero

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

   .. tab-item:: BEHAVIOR-1K
      :sync: openpi-sft-behavior

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env behavior
         source .venv/bin/activate

   .. tab-item:: RoboTwin
      :sync: openpi-sft-robotwin

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env robotwin
         source .venv/bin/activate

2. Prepare Dataset and Normalization Stats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **LeRobot dataset version**: ``openpi`` pins ``lerobot==0.1.0``, so local datasets must use **LeRobot v2.0 / v2.1** format (containing ``meta/info.json``, JSONL metadata files, and ``data/``); LeRobot v3.0 (Parquet metadata) is not supported directly.
- **Compute normalization statistics** using the exact same ``--config-name`` as training (written to ``./assets/<config_name>/<repo_id>/norm_stats.json``):

.. code-block:: bash

   python toolkits/lerobot/calculate_norm_stats.py \
     --config-name pi05_libero \
     --repo-id ./libero-data

.. warning::

   ``--config-name`` **must match training—never mix π₀ and π₀.₅ stats**. For example, ``pi0_libero`` enables delta-action transforms (``extra_delta_transform=True``) whereas ``pi05_libero`` disables them; mixing their stats severely corrupts action normalization.

3. Prepare FP32 Base Weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Official JAX ``pi05_base`` / ``pi0_base`` checkpoints store all weights in **FP32**. Convert directly to FP32 ``model.safetensors`` with RLinf's converter (avoid pre-quantizing to BF16, which causes higher initial loss over the first 50 steps), bundling the stats computed in Step 2:

.. code-block:: bash

   mkdir -p ./checkpoints/jax
   gcloud storage cp --recursive gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/

   # Convert to RLinf OpenPI FP32 weights (add --no-pi05 for π₀)
   python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
     --input-model ./checkpoints/jax/pi05_base \
     --input-norm-stats ./assets/pi05_libero/libero-data/norm_stats.json \
     --output-model ./pi05_base_openpi \
     --output-norm-stats ./pi05_base_openpi/physical-intelligence/libero/norm_stats.json \
     --action-dim 32 \
     --action-horizon 10 \
     --max-token-len 200

- Match ``--action-horizon`` to your task (10 for LIBERO π₀.₅ / ManiSkill, 20 for dual-Franka, 32 for BEHAVIOR, 50 for RoboTwin / LIBERO π₀).
- Official OpenPI PyTorch checkpoints (``paligemma_with_expert.*`` keys) are mapped automatically on load (or pre-converted via ``--mode openpi_pytorch_to_openpi``), though converting directly from JAX to FP32 is recommended.

4. Launch Training
~~~~~~~~~~~~~~~~~~

Shipped configs live in ``examples/sft/config/``. Override local paths via Hydra CLI:

.. list-table:: Shipped Configurations
   :header-rows: 1
   :widths: 22 40 16 22

   * - Task
     - Config (``examples/sft/config/``)
     - Model template
     - ``config_name``
   * - LIBERO π₀.₅ (recommended)
     - ``libero_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_libero``
   * - LIBERO π₀
     - ``libero_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_libero``
   * - BEHAVIOR-1K π₀.₅
     - ``behavior_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_behavior``
   * - RoboTwin π₀
     - ``robotwin_adjust_bottle_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_aloha_robotwin``
   * - Real-world Franka π₀
     - ``realworld_bin_relocation_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_realworld``
   * - Custom LeRobot
     - ``custom_sft_openpi.yaml``
     - ``model/pi0`` / ``pi0_5``
     - ``pi0_custom``

.. tab-set::

   .. tab-item:: LIBERO (π₀.₅ / π₀)
      :sync: libero

      .. code-block:: bash

         # π₀.₅ (FP32 master weights, openpi_cosine, EMA=0.999 enabled by default)
         bash examples/sft/run_vla_sft.sh libero_sft_openpi_pi05 \
           data.train_data_paths=./libero-data \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path=./assets/pi05_libero/libero-data/norm_stats.json

         # π₀
         bash examples/sft/run_vla_sft.sh libero_sft_openpi \
           data.train_data_paths=./libero-data \
           actor.model.model_path=./pi0_base_openpi

   .. tab-item:: BEHAVIOR-1K (π₀.₅)
      :sync: behavior

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh behavior_sft_openpi_pi05 \
           data.train_data_paths=./2025-challenge-demos \
           data.behavior_dataset_root=./2025-challenge-demos \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path=./assets/behavior-1k/2025-challenge-demos/norm_stats.json

      - ``data.use_skill: false`` trains on main-task text; ``true`` samples per-frame skill labels from ``data.task_subtasks`` (collapsed orchestrators in the dataset are not valid labels).

   .. tab-item:: RoboTwin (π₀)
      :sync: robotwin

      Download the processed `adjust_bottle <https://huggingface.co/datasets/RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data>`_ dataset (and optional reference weights `RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle <https://huggingface.co/RLinf/RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle>`_):

      .. code-block:: bash

         hf download RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data \
           --repo-type dataset --local-dir ./robotwin-adjust-bottle-data

         bash examples/sft/run_vla_sft.sh robotwin_adjust_bottle_sft_openpi \
           data.train_data_paths=./robotwin-adjust-bottle-data \
           actor.model.model_path=./pi0_base_openpi

      Update the task folder in ``actor.model.openpi_data.norm_stats_path`` when switching RoboTwin tasks.

   .. tab-item:: Custom LeRobot Dataset
      :sync: custom-lerobot

      Adapt or register a ``dataconfig`` (default ``pi0_custom``) matching your camera keys, state/action dimensions, and delta/absolute convention, compute ``norm_stats.json`` in Step 2, then launch:

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh custom_sft_openpi \
           data.train_data_paths=./custom-lerobot-data \
           actor.model.model_path=./pi0_base_openpi \
           +actor.model.openpi_data.norm_stats_path=./assets/pi0_custom/custom-lerobot-data/norm_stats.json

      For custom π₀.₅ training, copy ``examples/sft/config/libero_sft_openpi_pi05.yaml`` and update ``config_name``, ``action_dim``, ``num_action_chunks``, and ``discrete_state_input``.

JAX Alignment & Convergence Checklist
-------------------------------------

When authoring or customizing an OpenPI SFT YAML (especially for high-precision real-robot tasks), verify these five settings to match official OpenPI JAX loss curves and evaluation success rates:

.. important::

   **1. Always use FP32 master weights + openpi_fsdp (Critical)**

   - Required setup: ``actor.model.precision: fp32`` + ``actor.model.openpi.embed_dtype: bf16`` + ``hybrid_engines/openpi_fsdp@actor.fsdp_config`` with ``mixed_precision: {param_dtype: bf16, reduce_dtype: fp32, buffer_dtype: fp32}``.
   - **Never use** ``precision: null`` or ``bf16`` **with plain** ``hybrid_engines/fsdp``: this stores backbone weights in BF16 in-place and updates them directly in BF16 AdamW. At typical fine-tuning learning rates (``2.5e-5``–``5e-5``), nearly half of parameter updates round to zero, causing early loss divergence, late-stage stagnation, and poor real-world precision.
   - To save GPU memory, use ``sharding_strategy: full_shard`` + ``gradient_checkpointing: true`` (``use_reentrant: false``)—**do not** drop ``precision`` to ``bf16``.

2. **Enable EMA for evaluation stability**

   - Flow-matching policies benefit significantly from EMA at inference. Set ``actor.optim.ema_decay: 0.99`` (1k–10k steps) or ``0.999`` (10k–30k steps, matching official ``pi05_libero``).
   - EMA has negligible step overhead and does not alter training gradients. On checkpoint save, RLinf automatically exports EMA weights to ``actor/model_state_dict/full_weights.pt`` (backing up raw weights to ``raw_full_weights.pt``), so evaluation loads EMA weights automatically. Set ``actor.optim.ema_device: cpu`` if GPU memory is tight.

3. **Use the OpenPI cosine LR schedule**

   - Set ``lr_scheduler: "openpi_cosine"`` to match official JAX linear warmup (starting at ``peak_lr / (warmup + 1)``) + cosine decay. Do not use the deprecated ``warmup_style`` key.

4. **Keep action chunks and network horizon distinct**

   - ``openpi.action_horizon`` sets the network prediction horizon (inferred from ``config_name`` by default); ``num_action_chunks`` sets the env-executed chunk length. For BEHAVIOR and dual-Franka streaming loaders, set ``num_action_chunks`` equal to the network horizon.

5. **Custom π₀.₅ discrete state input padding rule**

   - When ``discrete_state_input: true``, do **not** zero-pad the state vector to 32 dims inside your custom ``Inputs`` transform before normalization and tokenization (let ``PadStatesAndActions`` pad afterwards), otherwise zero-padded dimensions get discretized into the text prompt.

.. dropdown:: Minimal JAX-Aligned YAML Template

   .. code-block:: yaml

      defaults:
        - model/pi0_5@actor.model
        - hybrid_engines/openpi_fsdp@actor.fsdp_config
        - _self_

      actor:
        model:
          precision: fp32
          openpi:
            task: sft
            embed_dtype: bf16
            config_name: "pi05_libero"
        optim:
          lr: 5.0e-5
          adam_beta1: 0.9
          adam_beta2: 0.95
          adam_eps: 1.0e-8
          weight_decay: 1.0e-10
          clip_grad: 1.0
          lr_scheduler: "openpi_cosine"
          lr_warmup_steps: 10000
          total_training_steps: 1000000
          min_lr: 5.0e-5
          ema_decay: 0.999
        fsdp_config:
          strategy: "fsdp"
          sharding_strategy: "full_shard"      # or no_shard / shard_grad_op
          use_orig_params: true
          gradient_checkpointing: true
          gradient_checkpointing_use_reentrant: false
          mixed_precision:
            param_dtype: bf16
            reduce_dtype: fp32
            buffer_dtype: fp32

Evaluation & Monitoring
-----------------------

- **Monitor training**: run ``tensorboard --logdir ./logs --port 6006`` to track ``train/loss``, ``train/grad_norm``, and ``train/learning_rate`` (see :doc:`Training metrics <../../reference/metrics>`).
- **Evaluate SFT checkpoints directly**: ``openpi`` evaluation loads ``.../checkpoints/global_step_<N>`` (resolving ``full_weights.pt``, i.e. EMA weights when enabled) without converting to ``model.safetensors``.
- **Match training metadata**: keep ``openpi.task: eval``, match ``config_name`` and ``num_action_chunks`` to training, and **explicitly pass** ``norm_stats_path``:

.. code-block:: bash

   bash evaluations/run_eval.sh robotwin robotwin_adjust_bottle_openpi_eval \
     rollout.model.model_path=./logs/checkpoints/global_step_30000 \
     rollout.model.openpi_data.norm_stats_path=./pi0_base_openpi/physical-intelligence/robotwin/adjust_bottle/norm_stats.json

To export a standalone OpenPI deployment directory, inspect ``python -m rlinf.utils.ckpt_convertor.openpi.convert --mode sft_to_openpi --help``; for generic FSDP / Megatron checkpoint conversion, see :doc:`Checkpoint conversion <../../guides/convertor>`.

.. dropdown:: Appendix: Built-in ``config_name`` Registry

   .. list-table::
      :header-rows: 1
      :widths: 44 56

      * - ``config_name``
        - Dataset / environment
      * - ``pi0_libero`` · ``pi05_libero``
        - LIBERO
      * - ``pi0_realworld``
        - Real-world Franka
      * - ``pi05_yam_joint``
        - Real-world Dual YAM
      * - ``pi05_so101_joint``
        - Real-world SO-101
      * - ``pi0_aloha_robotwin``
        - RoboTwin (ALOHA)
      * - ``pi05_behavior``
        - BEHAVIOR-1K (streaming loader)
      * - ``pi0_maniskill`` · ``pi05_maniskill``
        - ManiSkill
      * - ``pi05_metaworld``
        - MetaWorld
      * - ``pi05_calvin``
        - CALVIN
      * - ``pi05_dexjoco``
        - DexJoCo WaterPlant
      * - ``pi0_custom``
        - Custom LeRobot

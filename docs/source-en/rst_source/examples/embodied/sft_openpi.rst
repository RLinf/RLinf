OpenPI SFT
==========

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ vision-language-action models.

Run **full-parameter supervised fine-tuning (SFT)** for π₀ and π₀.₅ in RLinf using its native PyTorch implementation numerically aligned with the official OpenPI JAX reference—for direct deployment or RL cold start. For RL, visual short memory, or end-to-end real-robot guides, see :doc:`OpenPI <openpi_index>`.

Overview
--------

Fine-tune official OpenPI π₀ / π₀.₅ base weights in FP32 with BF16 compute, FSDP, and optional EMA on LeRobot datasets, then evaluate directly or export for standalone OpenPI deployment.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      π₀ · π₀.₅

   .. grid-item-card:: Method
      :text-align: center

      Full-Parameter SFT · VQA Co-Training · EMA

   .. grid-item-card:: Data
      :text-align: center

      LIBERO · BEHAVIOR-1K · RoboTwin · Custom LeRobot

   .. grid-item-card:: Hardware
      :text-align: center

      NVIDIA CUDA · 1+ GPUs (80 GB recommended; 48 GB with ``gradient_checkpointing``) · :ref:`Iluvatar CoreX <sft-openpi-hardware>`

| **You'll do:** install → download LeRobot v2.0/v2.1 dataset & compute ``norm_stats.json`` → convert official JAX base weights to FP32 → launch ``rlinf train`` → evaluate directly.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · ``gsutil`` (or ``gcloud``) for downloading official JAX checkpoints · a LeRobot v2.0 / v2.1 dataset (JSONL metadata + ``data/``; LeRobot v3.0 Parquet metadata is not supported directly).

.. _sft-openpi-hardware:

Setup and Run
-------------

.. include:: _setup_common.rst

Reference SFT configs under ``examples/sft/config/``:

.. list-table::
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
   * - LIBERO π₀.₅ + VQA Co-Train
     - ``libero_vqa_cotrain_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_libero``
   * - LIBERO π₀
     - ``libero_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_libero``
   * - :ref:`ManiSkill EEF preinsert <maniskill-eef-preinsert>`
     - ``maniskill_peg_preinsert_eef_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_maniskill_eef_rot6d``
   * - BEHAVIOR-1K π₀.₅
     - ``behavior_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_behavior``
   * - RoboTwin π₀
     - ``robotwin_adjust_bottle_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_aloha_robotwin``
   * - RoboTwin π₀.₅
     - ``robotwin_adjust_bottle_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_aloha_robotwin``
   * - Real-world Franka π₀
     - ``realworld_bin_relocation_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_realworld``
   * - Real-world Dual ARX X5 π₀.₅
     - ``realworld_sft_openpi_dual_arx5_tcp_rot6d.yaml``
     - ``model/pi0_5``
     - ``pi05_dualarx5_tcp_rot6d``
   * - Custom LeRobot
     - ``custom_sft_openpi.yaml``
     - ``model/pi0`` / ``pi0_5``
     - ``pi0_custom``

.. tab-set::

   .. tab-item:: LIBERO (π₀.₅ / π₀)
      :sync: libero

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

      **2. Download dataset and compute normalization stats**

      Download the LIBERO LeRobot v2.1 dataset and compute ``norm_stats.json`` with the exact same ``--config-name`` as training. Passing an absolute ``--repo-id`` writes ``norm_stats.json`` directly inside that dataset directory:

      .. code-block:: bash

         hf download physical-intelligence/libero --repo-type dataset --local-dir ./libero-data
         LIBERO_DATA_DIR="$(realpath ./libero-data)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_libero \
           --repo-id "${LIBERO_DATA_DIR}"

      .. warning::

         ``--config-name`` **must match training—never mix π₀ and π₀.₅ stats**. For example, ``pi0_libero`` enables delta-action transforms whereas ``pi05_libero`` disables them; mixing their stats severely corrupts action normalization.

      **3. Convert official JAX weights to FP32**

      Official JAX ``pi05_base`` / ``pi0_base`` checkpoints store all weights in **FP32**. Convert directly to FP32 ``model.safetensors`` (avoid pre-quantizing to BF16, which causes higher initial loss over the first 50 steps):

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/

         # Convert to RLinf OpenPI FP32 weights (add --no-pi05 for π₀)
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model ./checkpoints/jax/pi05_base \
           --input-norm-stats "${LIBERO_DATA_DIR}/norm_stats.json" \
           --output-model ./pi05_base_openpi \
           --output-norm-stats ./pi05_base_openpi/physical-intelligence/libero/norm_stats.json \
           --action-dim 32 \
           --action-horizon 10 \
           --max-token-len 200

      Match ``--action-horizon`` to your task (10 for LIBERO π₀.₅ / ManiSkill, 20 for dual-Franka / dual-ARX X5, 32 for BEHAVIOR, 50 for RoboTwin / LIBERO π₀). Official OpenPI PyTorch checkpoints (``paligemma_with_expert.*`` keys) are mapped automatically on load (or pre-converted via ``--mode openpi_pytorch_to_openpi``), though converting directly from JAX to FP32 is recommended.

      **4. Launch**

      .. code-block:: bash

         # π₀.₅ (FP32 master weights, openpi_cosine, EMA=0.999 enabled by default)
         rlinf train libero_sft_openpi_pi05 \
           data.train_data_paths="${LIBERO_DATA_DIR}" \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path="${LIBERO_DATA_DIR}/norm_stats.json"

         # π₀
         rlinf train libero_sft_openpi \
           data.train_data_paths="${LIBERO_DATA_DIR}" \
           actor.model.model_path=./pi0_base_openpi

   .. tab-item:: BEHAVIOR-1K (π₀.₅)
      :sync: behavior

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env behavior
         source .venv/bin/activate

      **2. Download dataset and prepare FP32 base weights**

      Download the BEHAVIOR-1K demonstration dataset and compute stats with ``--config-name pi05_behavior`` (converting ``pi05_base`` with ``--action-horizon 32`` as shown in the LIBERO tab):

      .. code-block:: bash

         hf download behavior-1k/2025-challenge-demos --repo-type dataset --local-dir ./2025-challenge-demos
         BEHAVIOR_DATA_DIR="$(realpath ./2025-challenge-demos)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_behavior \
           --repo-id "${BEHAVIOR_DATA_DIR}"

      **3. Launch**

      .. code-block:: bash

         rlinf train behavior_sft_openpi_pi05 \
           data.train_data_paths="${BEHAVIOR_DATA_DIR}" \
           data.behavior_dataset_root="${BEHAVIOR_DATA_DIR}" \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path="${BEHAVIOR_DATA_DIR}/norm_stats.json"

      ``data.use_skill: false`` trains on main-task text; ``true`` samples per-frame skill labels from ``data.task_subtasks`` (collapsed orchestrators in the dataset are not valid labels).

   .. tab-item:: RoboTwin (π₀)
      :sync: robotwin

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env robotwin
         source .venv/bin/activate

      **2. Download dataset**

      Download the processed `adjust_bottle <https://huggingface.co/datasets/RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data>`_ dataset (and optional reference weights `RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle <https://huggingface.co/RLinf/RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle>`_):

      .. code-block:: bash

         hf download RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data \
           --repo-type dataset --local-dir ./robotwin-adjust-bottle-data

      Convert ``pi0_base`` with ``--no-pi05 --action-horizon 50`` (following the conversion step in the LIBERO tab).

      **3. Launch**

      .. code-block:: bash

         rlinf train robotwin_adjust_bottle_sft_openpi \
           data.train_data_paths=./robotwin-adjust-bottle-data \
           actor.model.model_path=./pi0_base_openpi

      Update the task folder in ``actor.model.openpi_data.norm_stats_path`` when switching RoboTwin tasks.

   .. tab-item:: Iluvatar CoreX
      :sync: iluvatar

      OpenPI SFT is verified on one node of eight Iluvatar BI-V150 GPUs for π₀.₅ on RoboTwin ``adjust_bottle``. ``robotwin_adjust_bottle_sft_openpi_pi05.yaml`` places that run on GPUs ``0-7``. Other RoboTwin tasks, π₀, and RL are untested on this hardware.

      **1. Install**

      Use a CoreX host or container that already includes Iluvatar CoreX PyTorch. ``--platform iluvatar`` keeps that build.

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env robotwin --platform iluvatar
         source .venv/bin/activate

      **2. Download the dataset and compute normalization stats**

      Compute normalization stats with ``pi05_aloha_robotwin``, the same ``config_name`` this run trains with:

      .. code-block:: bash

         hf download RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data \
           --repo-type dataset --local-dir ./robotwin-adjust-bottle-data
         ROBOTWIN_DATA_DIR="$(realpath ./robotwin-adjust-bottle-data)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_aloha_robotwin \
           --repo-id "${ROBOTWIN_DATA_DIR}"

      **3. Convert π₀.₅ weights**

      Download ``pi05_base`` and convert it with ``--action-horizon 50``:

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model ./checkpoints/jax/pi05_base \
           --input-norm-stats "${ROBOTWIN_DATA_DIR}/norm_stats.json" \
           --output-model ./pi05_base_openpi \
           --output-norm-stats ./pi05_base_openpi/physical-intelligence/robotwin/adjust_bottle/norm_stats.json \
           --action-dim 32 \
           --action-horizon 50 \
           --max-token-len 200

      **4. Launch**

      If fewer than 8 GPUs are available, override ``cluster.component_placement`` and keep ``global_batch_size`` divisible by ``micro_batch_size × GPUs``:

      .. code-block:: bash

         rlinf train robotwin_adjust_bottle_sft_openpi_pi05 \
           data.train_data_paths="${ROBOTWIN_DATA_DIR}" \
           actor.model.model_path=./pi05_base_openpi

   .. tab-item:: Custom LeRobot Dataset
      :sync: custom-lerobot

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

      **2. Register data config and compute normalization stats**

      Adapt or register a data configuration (default ``pi0_custom``) matching your camera keys, state/action dimensions, and delta/absolute convention, then compute ``norm_stats.json`` with an absolute dataset path:

      .. code-block:: bash

         CUSTOM_DATA_DIR="$(realpath ./custom-lerobot-data)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi0_custom \
           --repo-id "${CUSTOM_DATA_DIR}"

      **3. Launch**

      .. code-block:: bash

         rlinf train custom_sft_openpi \
           data.train_data_paths="${CUSTOM_DATA_DIR}" \
           actor.model.model_path=./pi0_base_openpi \
           +actor.model.openpi_data.norm_stats_path="${CUSTOM_DATA_DIR}/norm_stats.json"

      For custom π₀.₅ training, copy ``examples/sft/config/libero_sft_openpi_pi05.yaml`` and update ``config_name``, ``action_dim``, ``num_action_chunks``, and ``discrete_state_input``.

Action and VQA Co-Training
--------------------------

Add a ``data.vqa`` block to train the policy on robot actions and VQA data together. Each training step computes the action loss and VQA cross-entropy loss, then combines them with ``data.vqa.loss_weight`` in one backward pass.

Prepare JSON, JSONL, or Parquet files (or a directory) with flat QA records (question, optional choices, and answer) or chat-style ``messages`` records. Images can be file paths, raw bytes, or omitted for text-only samples.

.. dropdown:: Example VQA JSONL records

   .. code-block:: json

      {"image": "images/frame_001.png", "question": "Which object is to the left of the mug?", "choices": ["bowl", "plate"], "correct_answer": "A"}
      {"messages": [{"role": "user", "content": [{"type": "image", "image": "images/frame_002.png"}, {"type": "text", "text": "Is the gripper open?"}]}, {"role": "assistant", "content": [{"type": "text", "text": "Yes"}]}]}

Configure the VQA stream under ``data.vqa``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Purpose
   * - ``data.vqa.train_data_paths``
     - Path, list of paths, or directory of VQA files.
   * - ``data.vqa.loss_weight``
     - Weight on the VQA cross-entropy loss (default ``0.2``; must be positive).
   * - ``data.vqa.micro_batch_size``
     - Per-GPU VQA batch size (defaults to ``actor.micro_batch_size``).
   * - ``data.vqa.global_batch_size``
     - Total VQA samples per optimizer step across all GPUs (defaults to ``micro_batch_size × world_size``, running VQA once per step on the final synced micro-batch to keep FSDP overhead low and GEMM utilization high).
   * - ``data.vqa.max_token_len``
     - Maximum combined question and answer token length (default ``256``). Long questions are trimmed first so answer tokens stay supervised, and batches pad to 64-token buckets for Tensor Core alignment.
   * - ``data.vqa.max_images``
     - Number of image slots per VQA sample, from 0 to 3 (default ``1``; set ``0`` for pure text-only VQA).
   * - ``data.vqa.tokenizer_path``
     - Optional local SentencePiece ``.model`` file or Hugging Face tokenizer directory (defaults to the standard PaliGemma tokenizer).

After completing the LIBERO setup above, run π₀.₅ action and VQA co-training with the bundled config:

.. code-block:: bash

   rlinf train libero_vqa_cotrain_sft_openpi_pi05 \
     data.train_data_paths="${LIBERO_DATA_DIR}" \
     data.vqa.train_data_paths=./vqa-data \
     actor.model.model_path=./pi05_base_openpi

Keep ``actor.model.openpi.train_expert_only: False`` when co-training so gradients reach the VLM backbone. During training, TensorBoard logs ``train/loss``, ``train/action_loss``, and ``train/vqa_loss``.

JAX Alignment & Convergence Checklist
-------------------------------------

When authoring or customizing an OpenPI SFT YAML (especially for high-precision real-robot tasks), verify these five settings to match official OpenPI JAX loss curves and evaluation success rates:

.. important::

   Always keep **FP32 master weights** (``actor.model.precision: fp32``) with ``hybrid_engines/openpi_fsdp@actor.fsdp_config``. Storing backbone weights in BF16 in-place with plain FSDP rounds nearly half of small fine-tuning updates (2.5e-5 to 5e-5) to zero, causing early loss divergence and poor real-world precision.

1. **Use FP32 master weights with OpenPI FSDP**: Keep FP32 master weights, BF16 embeddings (``actor.model.openpi.embed_dtype: bf16``), and the mixed-precision block shown in the template below. To save GPU memory, enable ``gradient_checkpointing: true`` with ``gradient_checkpointing_use_reentrant: false`` (and ``sharding_strategy: full_shard`` on multi-GPU runs) instead of dropping precision to BF16.
2. **Enable EMA for evaluation stability**: Flow-matching policies benefit significantly from EMA at inference. Set ``actor.optim.ema_decay`` to 0.99 (1k–10k steps) or 0.999 (10k–30k steps, matching official ``pi05_libero``). EMA adds negligible step overhead, exports smoothed weights to ``full_weights.pt`` while backing up raw weights to ``raw_full_weights.pt``, and supports ``actor.optim.ema_device: cpu`` when GPU memory is tight.
3. **Use the OpenPI cosine LR schedule**: Set ``lr_scheduler: "openpi_cosine"`` to match official JAX linear warmup (starting at ``peak_lr / (warmup + 1)``) + cosine decay. Do not use the deprecated ``warmup_style`` key.
4. **Keep action chunks and network horizon distinct**: ``openpi.action_horizon`` sets the network prediction horizon (inferred from ``config_name`` by default); ``num_action_chunks`` sets the env-executed chunk length. For BEHAVIOR and dual-Franka streaming loaders, set ``num_action_chunks`` equal to the network horizon.
5. **Avoid pre-padding discrete π₀.₅ states**: When ``discrete_state_input: true``, do not zero-pad the state vector to 32 dimensions inside your custom input transform before normalization and tokenization; let the standard state/action padding step pad afterwards so zero-padded entries are not discretized into the text prompt.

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

Visualization and Results
-------------------------

- **Monitor training**: Run ``tensorboard --logdir ./logs --port 6006`` to track ``train/loss``, ``train/grad_norm``, and ``train/learning_rate`` (see :doc:`Training metrics <../../reference/metrics>`).
- **Evaluate SFT checkpoints directly**: OpenPI evaluation loads ``./logs/<timestamp>-<config>/<experiment_name>/checkpoints/global_step_<N>`` directly (resolving ``full_weights.pt``, i.e. EMA weights when enabled) without converting to ``model.safetensors``.
- **Match training metadata**: Keep ``openpi.task: eval`` and match ``config_name``, action chunk length, and ``discrete_state_input`` to training (for example, LIBERO π₀.₅ SFT trains with ``discrete_state_input: False``). Pass normalization stats with ``++rollout.model.openpi_data.norm_stats_path=...`` so Hydra accepts the override even when the eval YAML omits the block:

.. code-block:: bash

   rlinf eval libero/libero_spatial_openpi_pi05_eval \
     rollout.model.model_path=./logs/<timestamp>-libero_sft_openpi_pi05/<experiment_name>/checkpoints/global_step_30000 \
     ++rollout.model.openpi.discrete_state_input=False \
     ++rollout.model.openpi_data.norm_stats_path="${LIBERO_DATA_DIR}/norm_stats.json"

To export a standalone OpenPI deployment directory, inspect ``python -m rlinf.utils.ckpt_convertor.openpi.convert --mode sft_to_openpi --help``; for generic FSDP / Megatron checkpoint conversion, see :doc:`Checkpoint conversion <../../guides/convertor>`.

.. dropdown:: Appendix: Built-in OpenPI Configuration Registry

   .. list-table::
      :header-rows: 1
      :widths: 44 56

      * - ``config_name``
        - Dataset / environment
      * - ``pi0_libero`` · ``pi05_libero``
        - LIBERO
      * - ``pi0_realworld``
        - Real-world Franka
      * - ``pi05_dualarx5_tcp_rot6d``
        - Real-world Dual ARX X5
      * - ``pi05_ur5e``
        - Real-world UR5e
      * - ``pi05_yam_joint``
        - Real-world Dual YAM
      * - ``pi05_so101_joint``
        - Real-world SO-101
      * - ``pi0_aloha_robotwin`` · ``pi05_aloha_robotwin``
        - RoboTwin (ALOHA)
      * - ``pi05_behavior``
        - BEHAVIOR-1K (streaming loader)
      * - ``pi0_maniskill`` · ``pi05_maniskill``
        - ManiSkill
      * - ``pi05_maniskill_eef_rot6d``
        - ManiSkill EEF preinsert (10D actions)
      * - ``pi05_metaworld``
        - MetaWorld
      * - ``pi05_calvin``
        - CALVIN
      * - ``pi05_dexjoco``
        - DexJoCo WaterPlant
      * - ``pi0_custom``
        - Custom LeRobot

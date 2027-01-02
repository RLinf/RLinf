Cosmos3 SFT
===========

Fine-tune NVIDIA Cosmos3-Edge or Cosmos3-Nano (OmniMoT video world model) on LIBERO demonstrations with FSDP2 SFT, and export the trained weights to a ``model_diffusers`` directory for :doc:`Cosmos3 SGLang Evaluation </rst_source/evaluations/guides/cosmos3_sglang>` or :ref:`Cosmos3-Edge Diffusion-NFT <diffusion-nft-cosmos3>`.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      Cosmos3-Edge · Cosmos3-Nano

   .. grid-item-card:: Methods
      :text-align: center

      FSDP2 SFT

   .. grid-item-card:: Data
      :text-align: center

      LIBERO (LeRobot v3)

   .. grid-item-card:: Hardware
      :text-align: center

      4–8× A800 / A100 80 GB GPU

| **You will:** install ``.venv`` → convert base weights to a DCP base checkpoint → download LIBERO data → run ``rlinf train`` → export a ``model_diffusers`` directory.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · Cosmos3 DCP base checkpoint · Wan2.2 VAE · LIBERO LeRobot v3 dataset.

Setup and Run
-------------

.. include:: _setup_common.rst

Running ``rlinf install`` clones the validated ``NVIDIA/cosmos-framework`` revision into ``.venv/cosmos-framework``, which includes the LIBERO action statistics file (``libero_native_frame_wise_relative_rot6d.json``). Export ``COSMOS_FRAMEWORK_PATH`` before installation to reuse a local checkout.

.. tab-set::

   .. tab-item:: Cosmos3-Edge

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero && source .venv/bin/activate

      **2. Download and Convert Base Weights**

      Download the pinned ``nvidia/Cosmos3-Edge`` checkpoint and Wan2.2 VAE:

      .. code-block:: bash

         hf download nvidia/Cosmos3-Edge \
           --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
           --local-dir ./assets/Cosmos3-Edge
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      Convert ``./assets/Cosmos3-Edge`` into a DCP base checkpoint inside ``.venv`` while pointing the tokenizer and VAE at local files:

      .. code-block:: bash

         COSMOS_DEVICE=cpu python -m cosmos_framework.scripts.convert_model_to_dcp \
           --checkpoint-path "$PWD/assets/Cosmos3-Edge" \
           --config-file "$VIRTUAL_ENV/cosmos-framework/cosmos_framework/inference/configs/model/Cosmos3-Edge.yaml" \
           --output-path "$PWD/assets/Cosmos3-Edge-DCP-py311" \
           --experiment-overrides \
             'model.config.tokenizer.bucket_name=""' \
             'model.config.tokenizer.object_store_credential_path_pretrained=""' \
             "model.config.tokenizer.vae_path=$PWD/assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" \
             model.config.vlm_config.tokenizer.repository=null \
             "model.config.vlm_config.tokenizer.tokenizer_type=$PWD/assets/Cosmos3-Edge"

      Keep ``./assets/Cosmos3-Edge`` on disk: SFT reads its tokenizer and processor metadata, and checkpoint export uses it as the template.

      **3. Download LIBERO Data**

      Download the four LIBERO LeRobot v3 suites (``data_type: libero_all`` requires at least 4 GPUs; for ``libero_10`` alone, download only ``libero_10``):

      .. code-block:: bash

         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

      **4. Launch SFT**

      Update the local paths in ``examples/sft/config/libero_sft_cosmos3_edge.yaml`` (the default ``micro_batch_size: 64`` / ``global_batch_size: 256`` targets 4 GPUs—set ``micro_batch_size: 32`` on 8 GPUs):

      .. code-block:: yaml

         data:
           train_data_paths: ./data/LIBERO_LeRobot_v3

         actor:
           model:
             model_path: ./assets/Cosmos3-Edge-DCP-py311
             tokenizer_path: ./assets/Cosmos3-Edge
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth

      Run Edge SFT from the repository root (logs and checkpoints write under ``logs/<timestamp>-libero_sft_cosmos3_edge/``):

      .. code-block:: bash

         rlinf train libero_sft_cosmos3_edge

   .. tab-item:: Cosmos3-Nano

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero && source .venv/bin/activate

      **2. Download and Convert Base Weights**

      Download ``nvidia/Cosmos3-Nano``, the Qwen3-VL tokenizer files, and Wan2.2 VAE:

      .. code-block:: bash

         hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano
         hf download Qwen/Qwen3-VL-8B-Instruct --include "*token*" "vocab.json" "merges.txt" --local-dir ./assets/Qwen3-VL-8B-Instruct-tokenizer
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      Convert ``./assets/Cosmos3-Nano`` into a DCP base checkpoint inside ``.venv``:

      .. code-block:: bash

         python -m cosmos_framework.scripts.convert_model_to_dcp \
           --checkpoint-path ./assets/Cosmos3-Nano \
           --no-use-ema-weights \
           -o ./assets/Cosmos3-Nano-DCP-py311

      **3. Download LIBERO Data**

      .. code-block:: bash

         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

      **4. Launch SFT**

      Update the local paths in ``examples/sft/config/libero_sft_cosmos3.yaml``:

      .. code-block:: yaml

         data:
           train_data_paths: ./data/LIBERO_LeRobot_v3

         actor:
           model:
             model_path: ./assets/Cosmos3-Nano-DCP-py311
             tokenizer_path: ./assets/Qwen3-VL-8B-Instruct-tokenizer
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth

      Run Nano SFT from the repository root (logs and checkpoints write under ``logs/<timestamp>-libero_sft_cosmos3/``):

      .. code-block:: bash

         rlinf train libero_sft_cosmos3

.. warning::

   Keep ``actor.model.load_to_device: false``. At startup, Cosmos3 builds both the online network (BF16) and the FP32 EMA replica on CPU before FSDP2 shards them; eager GPU loading causes OOM on an 80 GB GPU.

.. dropdown:: Key Configuration

   Shared Cosmos3 model defaults live in ``examples/embodiment/config/model/cosmos3.yaml``, extended by ``cosmos3_edge.yaml`` and ``cosmos3_nano.yaml``. Common SFT fields to adjust:

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - Field
        - Meaning
      * - ``actor.model.model_path``
        - Cosmos3 DCP base checkpoint directory.
      * - ``actor.model.tokenizer_path``
        - Local tokenizer directory (``./assets/Cosmos3-Edge`` for Edge; Qwen3-VL tokenizer directory for Nano).
      * - ``actor.model.wan_vae_path``
        - Path to ``Wan2.2_VAE.pth``.
      * - ``actor.model.load_to_device``
        - Keep ``false`` so FSDP2 shards weights directly from CPU onto GPUs.
      * - ``actor.model.ema_enabled``
        - Enables Cosmos3 power-EMA (rate 0.1); set ``false`` if GPU memory is tight.
      * - ``actor.micro_batch_size`` / ``global_batch_size``
        - Per-GPU micro-batch and global batch (Edge: 64 / 256 on 4 GPUs, set ``actor.micro_batch_size=32`` on 8 GPUs; Nano: 32 / 2048).
      * - ``runner.max_steps`` / ``save_interval``
        - Total training steps and checkpoint cadence (Edge: 10000 / 1000; Nano: 5000 / 500).

.. dropdown:: Action Representation (10-D rot6d vs 7-D axis-angle)

   Cosmos3 represents actions internally as 10-D rot6d, while LIBERO expects 7-D axis-angle:

   .. list-table::
      :header-rows: 1
      :widths: 24 20 56

      * - Representation
        - Dim
        - Composition
      * - ``raw_action_dim`` (model)
        - 10
        - 3 translation + 6 rot6d + 1 gripper
      * - ``action_dim`` (env)
        - 7
        - 3 translation + 3 axis-angle + 1 gripper

   The dataloader converts 7-D LIBERO actions to 10-D rot6d online and applies quantile normalization using ``cosmos-framework``'s built-in ``libero_native_frame_wise_relative_rot6d.json`` (computed at 20 FPS). If you train on 10 FPS community datasets, recompute a matching action statistics file and configure RL and evaluation (``action_stats_path``, with ``action_normalization: quantile_rot``) to use the same statistics.

Shard Long Sequences During SFT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To split a packed sequence across four actor ranks, set the following in the Nano or Edge SFT configuration:

.. code-block:: yaml

   actor:
     model:
       sft_context_parallel_size: 4

The default is 1. For larger groups, use FSDP2, keep ``disable_cosmos_parallelism: true``, and set ``data.num_workers`` to at least 1. The group size must divide the number of actor ranks. Use this setting only for SFT.

With eight ranks and a group size of four, two groups train in parallel. Within each group, ranks take turns reading one pack and sharing it over Gloo. All four ranks work on different parts of that sequence. RLinf multiplies the accumulation count by four to preserve the global batch size.

Keep the global batch size fixed and compare step time, peak memory and loss for group sizes 1 and 4. Sharing packs and exchanging attention data adds communication, so shorter sequences may run faster with the default.

.. _cosmos3-checkpoint-conversion:

Export Checkpoint
~~~~~~~~~~~~~~~~~

SFT saves FSDP2 weights to ``logs/<timestamp>-<config>/<experiment_name>/checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``. Export them to a ``model_diffusers`` directory before running :doc:`Cosmos3 SGLang Evaluation </rst_source/evaluations/guides/cosmos3_sglang>` or :ref:`Cosmos3-Edge Diffusion-NFT <diffusion-nft-cosmos3>`:

.. code-block:: bash

   # Cosmos3-Edge (using the downloaded HF snapshot as template)
   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<timestamp>-libero_sft_cosmos3_edge/libero_sft_cosmos3_edge/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt \
     --base-model-path ./assets/Cosmos3-Edge \
     --out ./assets/cosmos3-edge-policy-liberoall-10k

   # Cosmos3-Nano (pass --base-model-path with a Diffusers template, or omit it with LIBERO_ROOT in a cosmos-framework export env)
   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<timestamp>-libero_sft_cosmos3/libero_sft_cosmos3/checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt \
     --out ./assets/cosmos3-nano-policy-liberoall-5k

``convert_checkpoint`` validates all transformer keys and shapes, writes weights to ``<out>/model_diffusers``, and copies the tokenizer, VAE, scheduler, and config from ``--base-model-path`` when a template is given. Pass ``--use-ema-weights`` to export SFT EMA weights instead of online weights.

Choose an output directory that does not already exist and sits outside the base model directory. Without a local template, omit ``--base-model-path`` and set ``LIBERO_ROOT`` in a ``cosmos-framework`` export environment (transformers 4.57.x and diffusers 0.39.0).

Visualization and Results
-------------------------

Measured LIBERO SFT results on NVIDIA A800 80 GB GPUs:

.. list-table::
   :header-rows: 1
   :widths: 22 26 16 36

   * - Model
     - Config
     - Training Steps
     - Observed Result
   * - Cosmos3-Nano
     - ``libero_sft_cosmos3``
     - 5,000 (8 GPUs, GBS 2048)
     - ``train/loss`` drops from 15.4 to 1.5; ``train/flow_matching_loss_action`` drops from 1.41 to < 0.05; ``train/flow_matching_loss_vision`` drops from 0.145 to 0.10.
   * - Cosmos3-Edge
     - ``libero_sft_cosmos3_edge``
     - 10,000 (4–8 GPUs, GBS 256)
     - Exported ``model_diffusers`` directory reaches **83.4%** held-out ``eval/success_once`` over 500 LIBERO-Spatial trajectories.

Cosmos3-Nano's loss drops sharply during the 500-step warmup before converging by 5,000 steps; the 10,000-step Cosmos3-Edge checkpoint provides the starting model for :ref:`Cosmos3-Edge Diffusion-NFT <diffusion-nft-cosmos3>`.

Full 5,000-step Cosmos3-Nano SFT loss curves on LIBERO:

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-sft-training-loss.png
   :width: 100%
   :align: center
   :alt: Cosmos3-Nano SFT total training loss over 5,000 steps.

   Cosmos3-Nano SFT ``train/loss`` over 5,000 steps on LIBERO.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-sft-action-flow-matching-loss.png
   :width: 100%
   :align: center
   :alt: Cosmos3-Nano SFT action flow-matching loss over 5,000 steps.

   Cosmos3-Nano SFT ``train/flow_matching_loss_action`` over 5,000 steps on LIBERO.

Run ``tensorboard --logdir ./logs`` to monitor loss curves; see :doc:`Training Metrics </rst_source/reference/metrics>` for metric definitions.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Fix
   * - OOM at startup on an 80 GB GPU
     - Keep ``actor.model.load_to_device: false``; set ``actor.model.ema_enabled: false`` if memory remains tight.
   * - Action head shape mismatch when loading base weights
     - Confirm ``keys_to_skip_loading`` skips the base DROID 8-D action head (configured in ``examples/embodiment/config/model/cosmos3.yaml``).
   * - Hugging Face download hangs on an offline host
     - Pre-download ``Qwen/Qwen3-VL-8B-Instruct``, ``Wan-AI/Wan2.2-TI2V-5B`` (pinned ``Wan2.2_VAE.pth``), and ``Wan-AI/Wan2.2-TI2V-5B-Diffusers`` (VAE files) into ``HF_HOME``, then export ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``.
   * - Wrong actions or abnormal loss
     - Verify ``action_normalization`` (``quantile_rot``) and the RL/evaluation ``action_stats_path`` match the action statistics used during SFT.

Related Docs
------------

- :ref:`Cosmos3-Edge Diffusion-NFT <diffusion-nft-cosmos3>` — run Diffusion-NFT RL post-training on an exported Cosmos3-Edge ``model_diffusers`` directory with the SGLang rollout backend.
- :doc:`Cosmos3 SGLang Evaluation </rst_source/evaluations/guides/cosmos3_sglang>` — evaluate exported Cosmos3-Edge and Cosmos3-Nano ``model_diffusers`` directories on LIBERO-Spatial.
- :doc:`Training Metrics </rst_source/reference/metrics>` — definitions for training and evaluation scalars.
- :doc:`Resume Training </rst_source/guides/resume>` — configure checkpoint cadence and resume with ``runner.resume_dir``.

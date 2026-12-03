Cosmos3 SFT and NFT Training (LIBERO)
=====================================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-architecture.png
   :align: center
   :width: 90%

   Cosmos3 OmniMoT combines an autoregressive understanding tower and a diffusion generation tower.

Fine-tune NVIDIA Cosmos3-Nano or Cosmos3-Edge on LIBERO demonstrations with FSDP2, export checkpoints to Diffusers format, and run Diffusion-NFT reinforcement learning on Cosmos3-Edge with SGLang (or native Hugging Face) rollout.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      Cosmos3-Nano · Cosmos3-Edge · OmniMoT

   .. grid-item-card:: Methods
      :text-align: center

      SFT · Diffusion-NFT (GRPO)

   .. grid-item-card:: Data
      :text-align: center

      LIBERO (LeRobot v3)

   .. grid-item-card:: Hardware
      :text-align: center

      4–8× A800 / A100 80 GB GPU

| **You will:** install environments -> prepare base weights and LIBERO data -> run SFT -> export ``model_diffusers`` -> run Edge Diffusion-NFT RL training.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · Cosmos3 base checkpoint (DCP) · Wan2.2 VAE · LIBERO LeRobot v3 dataset (SFT only).

Installation
------------

.. include:: _setup_common.rst
   :end-before: Then set up the dependencies

Install the virtual environment matching your stage:

SFT and Native Hugging Face Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``.venv`` for Cosmos3-Nano or Cosmos3-Edge SFT, base weight DCP conversion, and native Hugging Face Diffusion-NFT training or evaluation:

.. tab-set::

   .. tab-item:: Global

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero
         source .venv/bin/activate

   .. tab-item:: China Mirror

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero --use-mirror
         source .venv/bin/activate

.. _cosmos3-sglang-install:

SGLang RL and Evaluation Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``.venv-sglang`` for SGLang-backed Cosmos3-Edge Diffusion-NFT training and SGLang evaluation. This installs LIBERO, the SGLang 0.5.19 Diffusion runtime with the Cosmos3 action-rollout extension, and ``cosmos-framework``:

.. tab-set::

   .. tab-item:: Global

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang
         source .venv-sglang/bin/activate

   .. tab-item:: China Mirror

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang --use-mirror
         source .venv-sglang/bin/activate

.. note::

   ``install.sh`` clones the validated ``NVIDIA/cosmos-framework`` revision into ``.venv/cosmos-framework`` and ``.venv-sglang/cosmos-framework``, including the LIBERO action normalization file.

   To reuse local checkouts instead of cloning, export ``COSMOS_FRAMEWORK_PATH`` or ``SGLANG_COSMOS3_PATH`` before installing.

Download and Convert Weights
----------------------------

Choose the base weights for the variant you plan to fine-tune. SFT loads DCP base checkpoints; Diffusion-NFT training and SGLang evaluation load exported Diffusers directories (``model_diffusers``).

Cosmos3-Edge Base Weights (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download the pinned ``nvidia/Cosmos3-Edge`` base weights and Wan2.2 VAE:

.. tab-set::

   .. tab-item:: Global

      .. code-block:: bash

         hf download nvidia/Cosmos3-Edge \
           --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
           --local-dir ./assets/Cosmos3-Edge
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

   .. tab-item:: China Mirror

      .. code-block:: bash

         export HF_ENDPOINT=https://hf-mirror.com
         hf download nvidia/Cosmos3-Edge \
           --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
           --local-dir ./assets/Cosmos3-Edge
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

Convert the Edge base weights to DCP inside ``.venv`` (overriding remote bucket and credential fields to read the local VAE file):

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

Keep ``./assets/Cosmos3-Edge`` on disk: SFT reads its tokenizer and processor metadata, and checkpoint export reuses it as a template.

Cosmos3-Nano Base Weights
~~~~~~~~~~~~~~~~~~~~~~~~~

Download ``nvidia/Cosmos3-Nano``, the Qwen3-VL tokenizer files, and Wan2.2 VAE:

.. tab-set::

   .. tab-item:: Global

      .. code-block:: bash

         hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano
         hf download Qwen/Qwen3-VL-8B-Instruct --include "*token*" "vocab.json" "merges.txt" --local-dir ./assets/Qwen3-VL-8B-Instruct-tokenizer
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

   .. tab-item:: China Mirror

      .. code-block:: bash

         export HF_ENDPOINT=https://hf-mirror.com
         hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano
         hf download Qwen/Qwen3-VL-8B-Instruct --include "*token*" "vocab.json" "merges.txt" --local-dir ./assets/Qwen3-VL-8B-Instruct-tokenizer
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

Convert the Nano base weights to DCP inside ``.venv``:

.. code-block:: bash

   python -m cosmos_framework.scripts.convert_model_to_dcp \
     --checkpoint-path ./assets/Cosmos3-Nano \
     --no-use-ema-weights \
     -o ./assets/Cosmos3-Nano-DCP-py311

.. _cosmos3-checkpoint-conversion:

Export RLinf Checkpoints to Diffusers Format
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After SFT (before running Diffusion-NFT or SGLang evaluation) or after NFT training (before evaluation), export the RLinf checkpoint into a ``model_diffusers`` directory using the matching base model directory (``./assets/Cosmos3-Edge`` or ``./assets/Cosmos3-Nano``) as a template:

.. code-block:: bash

   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<timestamp>-libero_sft_cosmos3_edge/libero_sft_cosmos3_edge/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt \
     --base-model-path ./assets/Cosmos3-Edge \
     --out ./assets/cosmos3-edge-policy-liberoall-10k

The converter validates every transformer key and shape, writes weights into ``<out>/model_diffusers``, and copies the template's tokenizer, VAE, scheduler, and config. The ``<out>/model_diffusers`` directory must not already exist and must lie outside ``--base-model-path``.

Choose ``--src`` by training stage:

- **SFT checkpoint:** ``.../checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``. Default exports online weights; pass ``--use-ema-weights`` to export SFT EMA weights instead.
- **Diffusion-NFT checkpoint:** ``.../checkpoints/global_step_<N>/actor/nft_rollout_state.pt`` (lagged NFT EMA weights used for rollout) or ``.../actor/model_state_dict/full_weights.pt`` (actor online weights). Omit ``--use-ema-weights`` for both files.

.. note::

   Without a local Diffusers template, omit ``--base-model-path`` and set ``LIBERO_ROOT`` in a cosmos-framework export environment (transformers 4.57.x + diffusers 0.39.0). Run ``python -m toolkits.cosmos3.convert_checkpoint --help`` for details.

Prepare Data
------------

This step is required for SFT only. If you already have an exported ``model_diffusers`` checkpoint and only want to run Diffusion-NFT RL, skip directly to **Run It**.

Download the four LIBERO LeRobot v3 suites into ``./data/LIBERO_LeRobot_v3``. ``data_type: libero_all`` distributes the four suites across at least 4 GPUs; for ``data_type: libero_10``, download only ``libero_10``:

.. tab-set::

   .. tab-item:: Global

      .. code-block:: bash

         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

   .. tab-item:: China Mirror

      .. code-block:: bash

         export HF_ENDPOINT=https://hf-mirror.com
         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

During training, the dataloader converts LIBERO's 7-D axis-angle actions (3 translation + 3 axis-angle + 1 gripper) into 10-D rot6d (3 translation + 6 rot6d + 1 gripper) and applies quantile normalization with ``libero_native_frame_wise_relative_rot6d.json`` (under ``.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/``).

That statistics file was computed at 20 FPS; if you train on 10 FPS community datasets, recompute matching statistics and keep ``action_normalization`` (``quantile_rot``) and ``action_stats_path`` consistent across training and evaluation.

Run It
------

Cosmos3-Edge SFT
~~~~~~~~~~~~~~~~

Activate ``.venv`` and set the local paths in ``examples/sft/config/libero_sft_cosmos3_edge.yaml``:

.. code-block:: yaml

   data:
     train_data_paths: ./data/LIBERO_LeRobot_v3

   actor:
     model:
       model_path: ./assets/Cosmos3-Edge-DCP-py311
       tokenizer_path: ./assets/Cosmos3-Edge
       wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
       action_stats_path: ./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

Launch Edge SFT from the repository root:

.. code-block:: bash

   bash examples/sft/run_vla_sft.sh libero_sft_cosmos3_edge

Cosmos3-Nano SFT
~~~~~~~~~~~~~~~~

Activate ``.venv`` and set the local paths in ``examples/sft/config/libero_sft_cosmos3.yaml``:

.. code-block:: yaml

   data:
     train_data_paths: ./data/LIBERO_LeRobot_v3

   actor:
     model:
       model_path: ./assets/Cosmos3-Nano-DCP-py311
       tokenizer_path: ./assets/Qwen3-VL-8B-Instruct-tokenizer
       wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
       action_stats_path: ./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

Launch Nano SFT from the repository root:

.. code-block:: bash

   bash examples/sft/run_vla_sft.sh libero_sft_cosmos3

RLinf writes SFT logs to ``logs/<timestamp>-<config>/`` and saves checkpoints every ``runner.save_interval`` steps under ``<log_path>/<experiment_name>/checkpoints/global_step_<N>/``.

Cosmos3-Edge Diffusion-NFT (SGLang)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Export your SFT checkpoint to ``model_diffusers`` (see :ref:`Export RLinf Checkpoints to Diffusers Format <cosmos3-checkpoint-conversion>`), activate ``.venv-sglang``, and set the three local paths in ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml`` (configured for 4× 80 GB GPUs collocated on ``0-3``):

.. code-block:: yaml

   actor:
     model:
       model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
       wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
       action_stats_path: ./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

Launch Diffusion-NFT training from the repository root:

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh libero_spatial_nft_cosmos3_edge_sglang

During initialization, RLinf launches SGLang Diffusion server instances across the rollout GPUs according to your parallelism config and stops them when training finishes.

.. note::

   To run Diffusion-NFT with native Hugging Face rollout instead of SGLang, activate ``.venv``, set the same three paths in ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_hf.yaml``, and run ``bash examples/embodiment/run_embodiment.sh libero_spatial_nft_cosmos3_edge_hf``.

After training finishes, export the final checkpoint (see :ref:`Export RLinf Checkpoints to Diffusers Format <cosmos3-checkpoint-conversion>`) and evaluate it with :doc:`Cosmos3 SGLang Evaluation </rst_source/evaluations/guides/cosmos3_sglang>`.

Visualization and Results
-------------------------

Launch TensorBoard to monitor training curves:

.. code-block:: bash

   tensorboard --logdir ./logs --port 6006

Key metrics during Cosmos3-Edge Diffusion-NFT runs:

- ``env/success_once`` and ``env/return``: LIBERO-Spatial training-rollout success rate and episode return.
- ``train/actor/nft_loss``, ``train/actor/total_loss``, and ``train/actor/grad_norm``: actor Diffusion-NFT loss, total loss, and gradient norm.
- ``time/sync_weights``: full baseline sync on step 0 followed by incremental patch syncs on later steps.

Measured 50-step training-rollout progression for ``libero_spatial_nft_cosmos3_edge_sglang`` on 4× A800 80 GB GPUs (64 envs, 4 rollout epochs, 256 trajectories per step, group size 8, ``lr: 1.0e-6``, FP32 master AdamW and FP32 EMA enabled):

.. list-table::
   :header-rows: 1
   :widths: 34 20 20 26

   * - Training Metric
     - Step 1
     - Step 50
     - Mean (Steps 41–50)
   * - ``env/success_once``
     - 79.30%
     - 96.48%
     - 95.82%
   * - ``env/return``
     - 3.9648
     - 4.8242
     - 4.7910

On the same 4× A800 setup, 4 independent DP1 SGLang servers with patch weight synchronization reach **1.71× rollout throughput** and **1.55× end-to-end step throughput** compared with native Hugging Face rollout. Over all 50 steps (including checkpoint saving and excluding worker and model initialization), total elapsed time is **6.19 hours for SGLang** versus **9.59 hours for HF**.

The curves below compare HF and SGLang with both FP32 options enabled alongside two SGLang ablations that disable either FP32 master weights or FP32 EMA. All four runs use the same 4× A800 setup (micro batch 16, global batch 1024, first 50 steps); faint lines show raw training-rollout success rates and bold lines show a trailing 5-step mean.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_time_success.png
   :width: 100%
   :align: center
   :alt: Training success rate versus elapsed time for HF, SGLang, and two FP32 ablations.

   Success rate versus elapsed training time.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_step_success.png
   :width: 100%
   :align: center
   :alt: Training success rate versus step for HF, SGLang, and two FP32 ablations.

   Success rate versus training step. Each curve represents one run.

In held-out evaluation over 500 LIBERO-Spatial trajectories (``eval/success_once``), Cosmos3-Edge improves from **83.4%** with the initial SFT weights (before NFT) to **98.0%** with the exported EMA weights after 50 NFT steps. To run held-out evaluation on your own checkpoints, see :doc:`Cosmos3 SGLang Evaluation </rst_source/evaluations/guides/cosmos3_sglang>`; for metric definitions, see :doc:`Training Metrics </rst_source/reference/metrics>`.

Configuration Parameters
------------------------

SFT Parameters
~~~~~~~~~~~~~~

Common SFT fields you may adjust in the YAML:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Parameter
     - Meaning
   * - ``actor.model.load_to_device``
     - Keeps FSDP2 sharding directly from CPU during initialization (``false``).
   * - ``actor.model.ema_enabled``
     - Enables Cosmos3 power-EMA (rate 0.1); set ``false`` if GPU memory is tight.
   * - ``actor.micro_batch_size`` / ``global_batch_size``
     - Per-GPU micro-batch and global batch (Nano: 32 / 2048; Edge: 64 / 256).
   * - ``runner.max_steps`` / ``save_interval`` / ``resume_dir``
     - Total optimizer steps, checkpoint save cadence, and optional resume directory.

Diffusion-NFT and SGLang Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Common fields for Diffusion-NFT training and SGLang rollout:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Parameter
     - Meaning
   * - ``actor.model.checkpoint_format``
     - Set to ``diffusers`` for RL so the exported policy loads with trained action heads and bundled tokenizer/processor.
   * - ``actor.optim.use_fp32_master_params`` / ``algorithm.nft_ema_fp32``
     - Both default to ``true`` so small ``lr: 1.0e-6`` updates and EMA weights accumulate in FP32 while forward/backward compute stays BF16.
   * - ``rollout.enable_offload`` / ``actor.enable_offload``
     - Offload rollout and actor weights between phases when collocated GPUs hit memory limits.
   * - ``weight_syncer/patch_syncer``
     - Requires ``tp_size: 1`` and resident weights (``dit_cpu_offload: false``); remove from ``defaults`` to switch to full sync when ``tp_size > 1``.
   * - ``rollout.sglang.server.dp_size`` / ``tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
     - Per-server parallelism (RLinf derives GPUs per server from their product). RL training requires ``cfg_parallel_degree: 1`` and single-node server instances.
   * - ``rollout.sglang.http_max_retries``
     - Must remain ``0`` during RL training so rollouts do not resample on retry.

Troubleshooting and Notes
-------------------------

Common issues during Cosmos3 SFT and Diffusion-NFT runs:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Symptom
     - Fix
   * - OOM on an 80 GB GPU during startup or collocated NFT
     - For SFT, keep ``actor.model.load_to_device: false`` (Cosmos3 builds both the online network and FP32 EMA replica on CPU before FSDP2 sharding). For collocated SGLang NFT, enable ``rollout.enable_offload`` and ``actor.enable_offload`` in the YAML.
   * - ``sglang version 0.0.0.dev... is not supported``
     - Reinstall ``.venv-sglang/sglang-cosmos3/python`` with ``SETUPTOOLS_SCM_PRETEND_VERSION=0.5.19 SGLANG_BUILD_RUST_EXTS=none uv pip install --no-deps --no-build-isolation -e .venv-sglang/sglang-cosmos3/python``.
   * - Action head shape mismatch when starting SFT
     - Confirm ``keys_to_skip_loading`` skips the base DROID 8-D action head (configured by default in ``examples/embodiment/config/model/cosmos3.yaml``).
   * - Hugging Face download hangs on an offline machine
     - Pre-download ``Qwen/Qwen3-VL-8B-Instruct``, ``Wan-AI/Wan2.2-TI2V-5B`` (pinned ``Wan2.2_VAE.pth``), and ``Wan-AI/Wan2.2-TI2V-5B-Diffusers`` (VAE files) into ``HF_HOME``.

       Export ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1`` before launching.
   * - Actions look wrong or success rate is near zero
     - Verify ``action_normalization``, ``action_stats_path``, ``num_inference_steps``, ``num_frames``, and ``size`` match between SFT and rollout.

Related Docs
~~~~~~~~~~~~

- :doc:`Cosmos3 SGLang Evaluation </rst_source/evaluations/guides/cosmos3_sglang>` — evaluate exported SFT or Diffusion-NFT checkpoints on LIBERO.
- :doc:`Training Metrics </rst_source/reference/metrics>` — definitions for ``env/``, ``train/``, ``rollout/``, and ``time/`` metrics.
- :doc:`Worker Placement Strategy </rst_source/concepts/placement>` — configure GPU placement across actor, env, and rollout workers.
- :doc:`Multi-Node Training </rst_source/guides/multi_node>` — scale Cosmos3 training across multiple nodes.
- :doc:`Resume Training </rst_source/guides/resume>` — configure checkpoint intervals and resume from saved steps.
- :doc:`Adapting an Embodied Model for SGLang </rst_source/extending/sglang_embodied_model>` — integrate additional embodied policies with SGLang rollout.

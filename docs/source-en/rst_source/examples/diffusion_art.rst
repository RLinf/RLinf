DiffusionART
============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/wan.png
   :align: center
   :width: 45%

   SD3 and Wan2.2 generation models trained with DiffusionART.

Fine-tune SD3 or Wan2.2 with DiffusionART to improve text rendering in images
and videos using OCR rewards. Complete the :doc:`shared setup <video_models>`,
then launch the image or video config.

For robot policies on LIBERO, see :ref:`LIBERO Object and Spatial (OpenPI π₀) <diffusion-art-libero>` and :ref:`Cosmos3-Edge on LIBERO-Spatial <diffusion-art-cosmos3>`.

Overview
--------

The image and video configs use LoRA, FSDP2, and deterministic ODE sampling, with OCR rewards for text accuracy. The LIBERO configs train OpenPI π₀ with FSDP or Cosmos3-Edge with FSDP2 and SGLang rollout, using sparse task-success rewards.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Algorithm
      :text-align: center

      DiffusionART

   .. grid-item-card:: Models
      :text-align: center

      SD3 / Wan2.2 / OpenPI π₀ / Cosmos3-Edge

   .. grid-item-card:: Environments / Data
      :text-align: center

      OCR prompts / LIBERO

   .. grid-item-card:: Training
      :text-align: center

      FSDP / FSDP2 · LoRA · BF16

Tasks
~~~~~

Choose the config for image or video generation.

.. list-table::
   :header-rows: 1
   :widths: 24 42 34

   * - Model
     - Config
     - Task
   * - SD3.5 Medium
     - ``sd3_art_ocr``
     - Image OCR
   * - Wan2.2 TI2V 5B
     - ``wan22_ti2v_5b_art_video_ocr``
     - Text-to-video OCR

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

Each generated sample receives one OCR score. For videos, the reward is the
mean score across sampled frames.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Value
     - Meaning
   * - Observation
     - A text prompt containing quoted target text.
   * - Action
     - A generated image or video.
   * - Reward
     - An OCR similarity score in ``[0, 1]``.

How ART Works
-------------

ART combines each prompt group's rewards and final latents into a shared
update direction. Training uses denoising states from the generated trajectories.
Both update windows share velocity targets frozen before the first update.

For the derivation and reference implementation, see the
`DiffusionART paper <https://arxiv.org/abs/2610.12572>`_,
`official code <https://github.com/vanzll/DiffusionART>`_, and
`project page <https://vanzll.github.io/diffusionart-project/>`_.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run
``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt
images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.
Both ART configs use CPU OCR; see :doc:`video_models` for full shared setup notes.

.. tab-set::

   .. tab-item:: SD3.5 Medium (Image OCR)

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion && source .venv/bin/activate

      **2. Download**

      Accept the SD3.5 Medium access terms on Hugging Face first, then download the checkpoint and OCR prompts:

      .. code-block:: bash

         hf download stabilityai/stable-diffusion-3.5-medium --local-dir ./stable-diffusion-3.5-medium
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. Launch**

      Set ``actor.model.model_path``, ``env.train.dataset.path``, and ``env.eval.dataset.path`` in ``examples/diffusion/config/sd3_art_ocr.yaml`` (adjust GPU placement with ``cluster.component_placement``), then launch:

      .. code-block:: bash

         rlinf train sd3_art_ocr

   .. tab-item:: Wan2.2 TI2V 5B (Video OCR)

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion && source .venv/bin/activate

      **2. Download**

      .. code-block:: bash

         hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir ./Wan2.2-TI2V-5B-Diffusers
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. Launch**

      Set ``actor.model.model_path``, ``env.train.dataset.path``, and ``env.eval.dataset.path`` in ``examples/diffusion/config/wan22_ti2v_5b_art_video_ocr.yaml`` (adjust GPU placement with ``cluster.component_placement``), then launch:

      .. code-block:: bash

         rlinf train wan22_ti2v_5b_art_video_ocr

Logs go under ``logs/<timestamp>-<config>/``. Training reports image OCR scores
as ``env/avg`` and video OCR scores as ``env/video_ocr``. For scalar definitions,
see :doc:`Training Metrics </rst_source/reference/metrics>`.

Configure ART Updates
~~~~~~~~~~~~~~~~~~~~~

Each round generates ``env.train.total_num_envs * env.train.rollout_epoch``
samples. The default ``algorithm.art_updates_per_rollout=2`` splits each round
into two updates, so ``actor.global_batch_size`` is half the samples per round.
For example, 96 environments and 12 rollout epochs give 1152 samples per round
and a global batch size of 576.

The main update settings are:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Setting
     - Effect
   * - ``algorithm.art_timestep_fraction``
     - Fraction of denoising states used for training: ``0.5`` for SD3, ``0.25`` for Wan.
   * - ``algorithm.art_guidance_gain``
     - Reward guidance scale; defaults to ``1.0``.
   * - ``algorithm.art_corrective_mask_enabled``
     - Enables the corrective movement mask; defaults to ``True``.
   * - ``algorithm.art_mask_threshold``
     - Movement threshold for the mask; defaults to ``1e-5`` with the ``sde_kl`` metric.

.. _diffusion-art-results:

Expected Results
----------------

The experiments use four NVIDIA A800 80 GB GPUs, Wan2.2 TI2V 5B, LoRA
(rank ``32``, alpha ``64``), FSDP2, BF16, and CPU OCR. Generation uses
512 × 512 resolution, five frames, ten denoising steps, and guidance scale ``1.0``.

ART uses the ``wan22_ti2v_5b_art_video_ocr`` config; NFT uses
``wan22_ti2v_5b_nft_video_ocr``. Training reward is the mean ``env/video_ocr``
over the last 5760 trajectories. For repeated runs, the table reports the mean
± sample standard deviation.

The first comparison uses ``video_level`` rewards for ART and ``frame_level``
rewards for NFT.

.. list-table:: Wan Video OCR at 40,320 Generated Trajectories
   :header-rows: 1
   :widths: 24 8 16 12 20 20

   * - Method
     - Runs
     - Trajectories per Round
     - Learning Rate
     - Training Reward
     - Training Time (h)
   * - ART
     - 1
     - 1152
     - 1e-4
     - 0.8584
     - 10.01
   * - NFT
     - 2
     - 576
     - 4e-4
     - 0.7565 ± 0.0544
     - 11.29 ± 0.52

With these configurations, ART's training reward at 40,320 trajectories is
**13.5% higher** and its training time **11.3% shorter** than the NFT averages. Training time comes
from the training-loop timer.

The second comparison matches trajectories per round and learning rate.
Both methods use ``video_level`` rewards, with one run each. The table compares
the first 29 rounds of each run.

.. list-table:: Wan Video OCR at 33,408 Generated Trajectories
   :header-rows: 1
   :widths: 18 22 18 22 20

   * - Method
     - Trajectories per Round
     - Learning Rate
     - Training Reward
     - Training Time (h)
   * - ART
     - 1152
     - 1e-4
     - 0.8446
     - 8.31
   * - NFT
     - 1152
     - 1e-4
     - 0.1076
     - 8.23

To reproduce the experiments, set the model and data paths in the chosen
config and apply these shared settings:

.. dropdown:: Advanced configuration (optional)

   .. code-block:: yaml

      cluster:
        component_placement:
          actor,env,rollout: "0-3"
      algorithm:
        group_size: 8
      actor:
        seed: 42
        model:
          wan22_ti2v_5b:
            max_generation_batch_size: 2
            compile_transformer_forward: True
            offload_auxiliary_modules: True
      env:
        train:
          total_num_envs: 96
          seed: 42
          reward:
            use_gpu: False
        eval:
          seed: 42
          reward:
            use_gpu: False
      runner:
        val_check_interval: -1

The batch and step settings for each configuration are below. Both NFT
configurations use ``algorithm.nft_tau=[1.0,0.01,0,70]``.

.. list-table:: Training Configurations
   :header-rows: 1
   :widths: 46 18 18 18

   * - Setting
     - ART, 1152/Round
     - NFT, 576/Round
     - NFT, 1152/Round
   * - ``env.train.rollout_epoch``
     - 12
     - 6
     - 12
   * - ``actor.global_batch_size``
     - 576
     - 288
     - 576
   * - ``actor.micro_batch_size``
     - 2
     - 1
     - 2
   * - ``actor.optim.lr``
     - 1e-4
     - 4e-4
     - 1e-4
   * - ``env.train.reward.reward_type``
     - ``video_level``
     - ``frame_level``
     - ``video_level``
   * - ``runner.max_epochs`` / ``runner.max_steps``
     - 70
     - 70
     - 200
   * - ``runner.save_interval``
     - 10
     - -1
     - 10

.. _diffusion-art-libero:

LIBERO Object and Spatial
-------------------------

Train OpenPI π₀ on complete LIBERO trajectories. Start with natural-anchor grouping for a single-task baseline, or use state clusters to compare actions at similar states.

.. list-table:: LIBERO ART Configurations
   :header-rows: 1

   * - Suite
     - Natural Anchor
     - State Clusters
   * - Object
     - ``libero_object_0_art_openpi``
     - ``libero_object_0_art_cluster_openpi``
   * - Spatial
     - ``libero_spatial_0_art_openpi``
     - ``libero_spatial_0_art_cluster_openpi``

Each configuration trains task 0 for 50 rounds by default.

Choose a Grouping Method
~~~~~~~~~~~~~~~~~~~~~~~~

**Natural anchor** (``algorithm.art_grouping=index``) compares trajectories that start from the same initial state. A state-dependent action reference helps account for their later divergence. Use this mode for the baseline with the broadest training coverage.

**State clusters** (``algorithm.art_grouping=cluster``) compare actions at nearby states within the same task. Only states assigned to a cluster contribute to training updates, so check coverage with ``train/actor/cluster_row_frac``.

This mode supports ``libero_object``, ``libero_spatial``, and ``libero_10`` (use the ``RLinf/RLinf-Pi0-LIBERO-Long-SFT`` checkpoint for ``libero_10``).

Setup and Run
~~~~~~~~~~~~~

The reported runs use four NVIDIA A800 80 GB GPUs. The configurations colocate actor, environment, and rollout components through ``cluster.component_placement``. See :doc:`../start/installation` for system prerequisites.

.. tab-set::

   .. tab-item:: OpenPI π₀

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env libero && source .venv/bin/activate

      **2. Download**

      .. code-block:: bash

         hf download RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT --local-dir ./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      **3. Launch**

      Train Object task 0 with natural-anchor grouping:

      .. code-block:: bash

         rlinf train libero_object_0_art_openpi \
           actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      For Spatial task 6 with state clusters:

      .. code-block:: bash

         rlinf train libero_spatial_0_art_cluster_openpi \
           actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT \
           'env.train.task_id_filter=[6]' 'env.eval.task_id_filter=[6]'

      To choose another single task, change both task filters. Evaluation runs every ten rounds; logs are written to ``logs/<timestamp>-<config>/``.

.. warning::

   The defaults create 128 training and 48 evaluation environments. Budget more than 448 GiB of host RAM; a four-A100 80 GB reproduction took about 12 minutes per round. For a smaller host, use 64 training environments with half the batch size, disable in-training evaluation, and save every ten rounds:

   .. code-block:: bash

      rlinf train libero_object_0_art_openpi \
        actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT \
        env.train.total_num_envs=64 actor.global_batch_size=1536 \
        runner.val_check_interval=-1 runner.save_interval=10

   This changes the rollout budget. The results below use the default 128 training environments.

.. dropdown:: Joint training on all ten Spatial tasks

   Both grouping methods train for 200 rounds. With ``env.eval.total_num_envs=48`` and ``env.eval.max_episode_steps=240``, ``env.eval.max_steps_per_rollout_epoch=2640`` covers all 500 evaluation states (``ceil(500 / 48) * 240 = 2640``).

   Replace ``libero_spatial_0_art_openpi`` with ``libero_spatial_0_art_cluster_openpi`` to run state-cluster grouping:

   .. code-block:: bash

      rlinf train libero_spatial_0_art_openpi \
        actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT \
        runner.max_steps=200 runner.max_epochs=200 \
        env.train.task_id_filter=null env.eval.task_id_filter=null \
        env.eval.max_steps_per_rollout_epoch=2640

Visualization and Results
~~~~~~~~~~~~~~~~~~~~~~~~~

All runs use four NVIDIA A800 80 GB GPUs, actor seed 42, and training/evaluation environment seed 0. Single-task evaluation runs 50 trajectories per evaluation; for repeated runs, the tables report the mean ± sample standard deviation.

.. list-table:: Natural-Anchor Single-Task Success Rates
   :header-rows: 1

   * - Task
     - Completed Runs
     - Round 50
   * - Object 0
     - 3
     - 99.3% ± 1.2%
   * - Spatial 0
     - 1
     - 94.0%
   * - Spatial 1
     - 1
     - 100.0%
   * - Spatial 2
     - 1
     - 100.0%
   * - Spatial 3
     - 1
     - 94.0%
   * - Spatial 4
     - 1
     - 88.0%
   * - Spatial 5
     - 1
     - 0.0%
   * - Spatial 6
     - 4
     - 97.0% ± 2.6%
   * - Spatial 7
     - 1
     - 86.0%
   * - Spatial 8
     - 2
     - 86.0% ± 2.8%
   * - Spatial 9
     - 2
     - 71.0% ± 4.2%

Spatial 5 starts from a 2.0% SFT baseline, so sparse binary rewards yield too few successful rollouts for reliable updates.

.. list-table:: State-Cluster Single-Task Success Rates
   :header-rows: 1

   * - Task
     - Completed Runs
     - Round 50
   * - Spatial 6
     - 2
     - 95.0% ± 1.4%
   * - Spatial 7
     - 1
     - 78.0%
   * - Spatial 8
     - 1
     - 86.0%
   * - Spatial 9
     - 1
     - 38.0%

Each joint run trains one policy on all ten Spatial tasks for 200 rounds and evaluates 500 trajectories per evaluation.

.. list-table:: Joint Ten-Task Spatial Success Rates
   :header-rows: 1

   * - Grouping
     - Completed Runs
     - Round 200
     - Best Success
     - Best Round
   * - Natural anchor
     - 1
     - 74.0%
     - 75.0%
     - 190
   * - State clusters
     - 1
     - 72.6%
     - 77.6%
     - 170

Run ``tensorboard --logdir ./logs`` and watch ``eval/success_once``. For clusters, ``train/actor/cluster_row_frac`` reports coverage and ``train/actor/cluster_active_frac`` reports the fraction of clusters with nonzero guidance. See :doc:`../reference/metrics` for shared training and evaluation metrics.

The defaults evaluate during training and leave checkpoint saving disabled. For :doc:`standalone LIBERO evaluation <../evaluations/guides/libero>`, enable ``runner.save_interval=10`` and adapt the π₀ configuration ``libero_goal_openpi_eval`` to your task suite and episode budget. The guide's Spatial/Object OpenPI presets use π₀.₅.

Keep ``rollout.model.model_path`` pointed at the downloaded SFT model for its normalization statistics. Set ``runner.ckpt_path`` to the saved ``actor/model_state_dict/full_weights.pt``.

.. _diffusion-art-cosmos3:

Cosmos3-Edge on LIBERO-Spatial
------------------------------

Train a Cosmos3-Edge SFT policy on LIBERO-Spatial with DiffusionART using ``libero_spatial_art_cosmos3_edge_sglang``. This recipe runs on 4× NVIDIA A800 / A100 80 GB GPUs with natural-anchor grouping (``algorithm.art_grouping: index``) and the SGLang rollout backend.

Setup and Run
~~~~~~~~~~~~~

Prepare an exported Cosmos3-Edge SFT ``model_diffusers`` directory (:ref:`Export Checkpoint <cosmos3-checkpoint-conversion>` in :doc:`Cosmos3 SFT <embodied/sft_cosmos3>`) and ``Wan2.2_VAE.pth``. If you already built ``.venv-sglang`` in :ref:`Cosmos3-Edge Diffusion-NFT <cosmos3-sglang-install>`, activate it and skip installation.

.. tab-set::

   .. tab-item:: SGLang Rollout

      **1. Install**

      Install LIBERO, SGLang 0.5.19 with Cosmos3 action rollout, and ``cosmos-framework`` into ``.venv-sglang``:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate

      **2. Launch**

      Launch training with your local checkpoint, VAE, and action statistics paths:

      .. code-block:: bash

         rlinf train libero_spatial_art_cosmos3_edge_sglang --venv .venv-sglang \
           actor.model.model_path=./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers \
           actor.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           actor.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      At startup, RLinf launches one SGLang server per rollout GPU and shuts them down when training finishes. RLinf saves logs and checkpoints under ``logs/<timestamp>-libero_spatial_art_cosmos3_edge_sglang/``.

.. dropdown:: Key Settings and Checkpoint Export

   Main settings in ``examples/embodiment/config/libero_spatial_art_cosmos3_edge_sglang.yaml``:

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Field
        - Meaning
      * - ``algorithm.art_timestep_fraction``
        - Defaults to ``0.25``, preselecting 7 of 30 denoising steps per decision on the SGLang server.
      * - ``actor.global_batch_size``
        - Set to ``512`` for 64 environments × 16 decisions split across two disjoint ART updates.
      * - ``rollout.enable_offload`` / ``actor.enable_offload``
        - Enable both if shared GPUs run out of GPU memory between the rollout and actor phases.

   After training finishes, export the saved actor weights to a ``model_diffusers`` directory for :doc:`Cosmos3 SGLang Evaluation <../evaluations/guides/cosmos3_sglang>`:

   .. code-block:: bash

      python -m toolkits.cosmos3.convert_checkpoint \
        --src ./logs/<timestamp>-libero_spatial_art_cosmos3_edge_sglang/libero_spatial_art_cosmos3_edge_sglang/checkpoints/global_step_50/actor/model_state_dict/full_weights.pt \
        --base-model-path ./assets/Cosmos3-Edge \
        --out ./assets/cosmos3-edge-art-step50

Run ``tensorboard --logdir ./logs`` to monitor ``env/success_once`` and ``env/return`` (see :doc:`../reference/metrics`). After exporting the checkpoint above, run 500-trajectory evaluation with :doc:`Cosmos3 SGLang Evaluation <../evaluations/guides/cosmos3_sglang>`.

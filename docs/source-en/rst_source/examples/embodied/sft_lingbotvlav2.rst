LingbotVLA 2.0 Supervised Fine-Tuning
=====================================

Run full-parameter RoboTwin supervised fine-tuning (SFT) from the LingbotVLA 2.0 Foundation Base with RLinf.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      LingbotVLA 2.0

   .. grid-item-card:: Methods
      :text-align: center

      Full-parameter SFT

   .. grid-item-card:: Data
      :text-align: center

      RoboTwin multi-dataset manifest

   .. grid-item-card:: Hardware
      :text-align: center

      1 node · 8 GPUs (80 GB)

**Prerequisites:** :doc:`Installation </rst_source/start/installation>` · LingbotVLA 2.0 environment (with source at ``./.venv/lingbot-vla-v2``) · Foundation Base, Qwen3-VL, and MoGe-2 weights · RoboTwin HDF5 demonstrations · RoboTwin repo and scene assets for Step 5 evaluation.

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 26 28 22

   * - Environment
     - Task / Suite
     - Config / Weights
     - Focus
   * - RoboTwin
     - Click Bell
     - ``robotwin_sft_lingbotvlav2``
     - Fine-tune the Foundation Base with depth and video teachers.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: RoboTwin

      **1. Install**

      Follow :doc:`installation </rst_source/start/installation>` and the installation step in :doc:`LingbotVLA 2.0 <lingbotvlav2>` to prepare and activate the ``lingbotvlav2`` environment. The installer clones the upstream source to ``./.venv/lingbot-vla-v2`` and installs the LeRobot v3 and ``utils3d`` dependencies required for SFT.

      **2. Download**

      Download the Foundation Base, tokenizer, and MoGe-2 weights:

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b --local-dir ./lingbot-vla-v2-6b
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct
         hf download Ruicheng/moge-2-vitb-normal model.pt --local-dir ./moge-2-vitb-normal

      Use ``robbyant/lingbot-vla-v2-6b`` as the SFT starting checkpoint. The :doc:`PPO recipe <lingbotvlav2>` uses the separate ``robbyant/lingbot-vla-v2-6b-robotwin`` post-training checkpoint.

      **3. Prepare the Data**

      Download and extract the `RoboTwin Click Bell demonstrations <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset/click_bell>`__ (containing ``data/episode<i>.hdf5`` and ``instructions/episode<i>.json``), convert them to LeRobot v3 format, and write a dataset manifest:

      .. code-block:: bash

         hf download TianxingChen/RoboTwin2.0 dataset/click_bell/aloha-agilex_clean_50.zip --repo-type dataset --local-dir ./click_bell
         unzip -q ./click_bell/dataset/click_bell/aloha-agilex_clean_50.zip -d ./click_bell
         PYTHONPATH="$PWD" python toolkits/lerobot/convert_robotwin_to_lerobot.py \
           --raw-root ./click_bell/aloha-agilex_clean_50 \
           --output-root ./robotwin_lerobot/click_bell_clean_50
         printf 'robotwin %s\n' "$PWD/robotwin_lerobot/click_bell_clean_50" > ./robotwin_train.txt

      The converter reports the number of episodes and frames written. Each line in ``robotwin_train.txt`` pairs a robot name with its LeRobot dataset path.

      **4. Train**

      Copy the upstream RoboTwin training config from ``./.venv/lingbot-vla-v2``:

      .. code-block:: bash

         cp ./.venv/lingbot-vla-v2/configs/vla/robotwin/robotwin.yaml ./robotwin.yaml

      In ``./robotwin.yaml``, update only the keys below so the teacher paths point to the absolute paths downloaded in step 2:

      .. code-block:: yaml

         train:
           enable_gradient_checkpointing: true
           align_params:
             use_future_video: true
             depth:
               model_type: MoRGBD
               use_future_depth: true
               moge_path: /path/to/moge-2-vitb-normal/model.pt
               morgbd_path: /path/to/lingbot-vla-v2-6b/depth/model.pt
             video:
               ckpt_path: /path/to/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth
               config_path: /path/to/lingbot-vla-v2-6b/dino_video/config.yaml

      Your copied ``./robotwin.yaml`` controls the attention backend, gradient checkpointing, and robot mapping directory; each manifest entry loads its robot YAML and normalization stats from that directory by name.

      Launch 8-GPU full-parameter SFT with Muon (32 samples per GPU, global batch size 256, 10,000 updates):

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robotwin_sft_lingbotvlav2 \
           actor.model.model_path=./lingbot-vla-v2-6b \
           actor.model.tokenizer_path=./Qwen3-VL-4B-Instruct \
           actor.model.lingbotvlav2.training_config_path=./robotwin.yaml \
           data.train_data_paths=./robotwin_train.txt \
           runner.logger.log_path=./logs/lingbotvlav2-sft

      Checkpoints are written under ``./logs/lingbotvlav2-sft/robotwin_sft_lingbotvlav2/checkpoints/``. Monitor ``train/loss`` and ``train/l1_loss`` with ``tensorboard --logdir ./logs --port 6006`` (see :doc:`Training metrics <../../reference/metrics>`).

      **5. Evaluate**

      Evaluation runs on 2 GPUs (GPU 0 for rollout, GPU 1 for RoboTwin) with 2 default environments and reports ``eval/success_once`` (with videos saved under ``../results/video/eval``).

      Keep ``rollout.model.model_path`` pointed at the Foundation Base (``./lingbot-vla-v2-6b``) and pass the same ``./robotwin.yaml`` copy from step 4 so the alignment heads match; pass the trained weights via ``runner.ckpt_path``:

      .. code-block:: bash

         export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$PWD/RoboTwin}"
         export ROBOTWIN_ASSETS_PATH="$ROBOTWIN_PATH"
         export SFT_CHECKPOINT_DIR="$PWD/logs/lingbotvlav2-sft/robotwin_sft_lingbotvlav2/checkpoints/global_step_10000"
         bash evaluations/run_eval.sh robotwin robotwin_click_bell_lingbotvlav2_sft_eval \
           runner.ckpt_path="${SFT_CHECKPOINT_DIR}/actor/model_state_dict/full_weights.pt" \
           rollout.model.model_path=./lingbot-vla-v2-6b \
           rollout.model.tokenizer_path=./Qwen3-VL-4B-Instruct \
           rollout.model.lingbotvlav2.training_config_path=./robotwin.yaml

      See the :doc:`RoboTwin evaluation guide <../../evaluations/guides/robotwin>` for seed coverage, placement, and video options.

      .. dropdown:: Advanced configuration (optional)

         - **Resume training**: set ``runner.resume_dir`` to a saved ``global_step_N`` directory, keep the full checkpoint (including ``actor/data.pt`` and ``actor/rng.pt``), and use the same ``./robotwin.yaml`` and GPU count (see :doc:`Checkpoint resume <../../guides/resume>`).
         - **Attention backend**: SFT trains with ``flex_cached`` over the full sequence, while PPO and evaluation decode with ``eager`` over the cached prefix.
         - **Next steps**: continue RL post-training with :doc:`LingbotVLA 2.0 RL <lingbotvlav2>`.

         .. warning::

            If you enable ``data.image_augment`` in ``./robotwin.yaml``, set RLinf's ``data.num_workers=0`` from the start of training so checkpoint resume remains deterministic.

Visualization and Results
-------------------------

Launch TensorBoard with ``tensorboard --logdir ./logs --port 6006`` to track ``train/l1_loss`` (action loss) and ``train/loss`` (total loss).

As a parity reference on RoboTwin Click Alarmclock (10,000 full-parameter updates, global batch size 256), upstream LingbotVLA 2.0 and RLinf matched closely: the mean absolute difference across per-update ``train/l1_loss`` was 0.000293, and the final 1,000-step mean was 0.006710 (upstream) vs. 0.006748 (RLinf).

`View the 10,000-step action and total loss curves <https://github.com/user-attachments/assets/9bd526bf-bf38-4d35-a573-1f63d34b652f>`__.

Offline CUDA replay of both Step 10000 checkpoints across four recorded RoboTwin episodes measured an action MAE of 0.00451 over 399 valid frames.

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

      1 node · 8 GPUs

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

      Follow :doc:`installation </rst_source/start/installation>` and the installation step in :doc:`LingbotVLA 2.0 <lingbotvlav2>` to prepare and activate its environment. Install the depth teacher's extra dependency from the RLinf repository root.

      .. code-block:: bash

         uv pip install "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"

      **2. Download**

      Download the Foundation Base, tokenizer, and MoGe-2 weights.

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b --local-dir ./lingbot-vla-v2-6b
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct
         hf download Ruicheng/moge-2-vitb-normal model.pt --local-dir ./moge-2-vitb-normal

      Use ``robbyant/lingbot-vla-v2-6b`` as the SFT starting checkpoint. The :doc:`PPO recipe <lingbotvlav2>` uses the separate ``robbyant/lingbot-vla-v2-6b-robotwin`` post-training checkpoint.

      **3. Prepare the Data**

      Download ``aloha-agilex_clean_50.zip`` from the `RoboTwin Click Bell dataset release <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset/click_bell>`__ and extract it under ``./click_bell``. The extracted dataset contains ``data/episode<i>.hdf5`` and ``instructions/episode<i>.json``.

      .. code-block:: bash

         PYTHONPATH="$PWD" python toolkits/lerobot/convert_robotwin_to_lerobot.py \
           --raw-root ./click_bell/aloha-agilex_clean_50 \
           --output-root ./robotwin_lerobot/click_bell_clean_50

      The converter reports the number of episodes and frames written. Create ``robotwin_train.txt`` with one ``robot_name dataset_path`` entry per dataset:

      .. code-block:: text

         robotwin /path/to/robotwin_lerobot/click_bell_clean_50

      **4. Train**

      This LingBot-VLA V2 SFT entry point uses the Official recipe (``actor.model.trainability_source: official``).

      Copy ``configs/vla/robotwin/robotwin.yaml`` from the source directory you set up in step 1. Update only the keys shown below in the copy. Replace the example teacher paths with the absolute paths to the files from step 2.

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

      Set these paths in ``examples/sft/config/robotwin_sft_lingbotvlav2.yaml``. Use the source directory from step 1 for ``config_path`` and point ``training_config_path`` to the edited copy of ``robotwin.yaml``.

      .. code-block:: yaml

         actor:
           model:
             model_path: /path/to/lingbot-vla-v2-6b
             tokenizer_path: /path/to/Qwen3-VL-4B-Instruct
             lingbotvlav2:
               config_path: /path/to/lingbot-vla-v2
               training_config_path: /path/to/your/robotwin.yaml
               robot_config_path: /path/to/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: /path/to/lingbot-vla-v2/assets/norm_stats/robotwin.json
         data:
           train_data_paths: /path/to/robotwin_train.txt

      Use the upstream recipe to select the training attention backend and robot mapping directory.

      Each manifest entry selects a robot YAML in that directory by name. Set ``robot_config_path`` to the YAML selected for the robot you will evaluate. Set ``stats_path`` to the file named by ``norm_stats`` in that YAML. Relative ``norm_stats`` paths start at the LingBot-VLA V2 source directory.

      The example uses Muon on one node with 8 GPUs, 32 samples per GPU, a global batch size of 256, and a 10,000-update scheduler.

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robotwin_sft_lingbotvlav2

      The launcher writes logs under ``logs/<timestamp>-robotwin_sft_lingbotvlav2/`` and checkpoints under its ``robotwin_sft_lingbotvlav2/checkpoints/`` subdirectory. Track ``train/l1_loss`` in TensorBoard. See :doc:`Training metrics <../../reference/metrics>` for the metric list.

      To resume, set ``runner.resume_dir`` to the saved ``global_step_N`` directory. Keep the entire checkpoint, including ``actor/data.pt`` and ``actor/rng.pt``, and use the same training configuration and GPU count.

      If you enable ``data.image_augment`` in the upstream recipe, set RLinf’s ``data.num_workers`` to 0 from the start to support resume.

      **5. Evaluate**

      SFT uses ``flex_cached`` to process the full sequence in one pass. Evaluation reuses the prefix KV cache, which makes the key sequence longer than the query sequence. It uses ``eager`` because the current ``flex_cached`` mask assumes equal lengths.

      The upstream RoboTwin workflow makes the same backend choices in its `SFT recipe <https://github.com/robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/configs/vla/robotwin/robotwin.yaml#L36>`__ and `deployment policy <https://github.com/robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/deploy/lingbot_vla_v2_policy.py#L289-L290>`__.

      Evaluation uses GPU 0 for rollout and GPU 1 for RoboTwin. Set ``ROBOTWIN_PATH`` to your existing checkout if it is outside the RLinf repository. Copy the model paths from training into ``rollout.model`` in ``evaluations/robotwin/robotwin_click_bell_lingbotvlav2_sft_eval.yaml``.

      Keep the alignment heads enabled to match the SFT checkpoint. Set ``SFT_CHECKPOINT_DIR`` to the absolute path of your ``global_step_N`` directory. Pass the full weights file saved by RLinf.

      .. code-block:: bash

         export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$PWD/RoboTwin}"
         export ROBOTWIN_ASSETS_PATH="$ROBOTWIN_PATH"
         bash evaluations/run_eval.sh robotwin robotwin_click_bell_lingbotvlav2_sft_eval \
           runner.ckpt_path="${SFT_CHECKPOINT_DIR}/actor/model_state_dict/full_weights.pt"

Visualization and Results
-------------------------

A controlled Click Alarmclock run used the rev05 experimental implementation for RLinf. Official and RLinf each ran 10,000 full-parameter updates at global batch size 256. The mean absolute difference between per-update action losses was 0.000293. Over the last 1,000 updates, mean action loss was 0.006710 for Official and 0.006748 for RLinf.

`View the 10,000-step action and total loss curves <https://github.com/user-attachments/assets/9bd526bf-bf38-4d35-a573-1f63d34b652f>`__.

Offline CUDA replay of the same run used both Step 10000 checkpoints and four recorded RoboTwin episodes with the Official evaluator. The action MAE between checkpoints was 0.00451 over 399 valid frames.

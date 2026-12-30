LingbotVLA 2.0 Supervised Fine-Tuning
=====================================

Run full-parameter supervised fine-tuning (SFT) from the LingbotVLA 2.0 Foundation Base on RoboTwin and Robbyant R2 demonstrations with RLinf.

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

      RoboTwin · Robbyant R2 LeRobot

   .. grid-item-card:: Hardware
      :text-align: center

      1 node · 8 GPUs (80 GB)

**Prerequisites:** :doc:`Installation </rst_source/start/installation>` · LingbotVLA 2.0 environment (with source at ``./.venv/lingbot-vla-v2``) · Foundation Base and Qwen3-VL weights (plus MoGe-2 for RoboTwin distillation) · RoboTwin HDF5 or Robbyant R2 LeRobot demonstrations.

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
           align_params:
             depth:
               moge_path: /path/to/moge-2-vitb-normal/model.pt
               morgbd_path: /path/to/lingbot-vla-v2-6b/depth/model.pt
             video:
               ckpt_path: /path/to/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth
               config_path: /path/to/lingbot-vla-v2-6b/dino_video/config.yaml

      Your copied ``./robotwin.yaml`` controls the attention backend, gradient checkpointing, and robot mapping directory; each manifest entry loads its robot YAML and normalization stats from that directory by name.

      Fill in the data and model paths in ``examples/sft/config/robotwin_sft_lingbotvlav2.yaml``:

      .. code-block:: yaml

         data:
           train_data_paths: ./robotwin_train.txt

         actor:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               config_path: ./.venv/lingbot-vla-v2
               training_config_path: ./robotwin.yaml

      Launch 8-GPU full-parameter SFT with Muon (32 samples per GPU, global batch size 256, 10,000 updates):

      .. code-block:: bash

         rlinf train robotwin_sft_lingbotvlav2

      Checkpoints are written under ``logs/<timestamp>-robotwin_sft_lingbotvlav2/robotwin_sft_lingbotvlav2/checkpoints/`` (see :doc:`Training metrics <../../reference/metrics>` for all logged metrics and logger backends).

      **5. Evaluate**

      Evaluation runs on 2 GPUs (GPU 0 for rollout, GPU 1 for RoboTwin) with 2 default environments and reports ``eval/success_once`` (with videos saved under ``logs/<timestamp>-robotwin_click_bell_lingbotvlav2_sft_eval/video/eval/``).

      Fill in the checkpoint, asset, and model paths in ``evaluations/robotwin/robotwin_click_bell_lingbotvlav2_sft_eval.yaml``, keeping ``model_path`` pointed at the Foundation Base (``./lingbot-vla-v2-6b``) and ``training_config_path`` pointed at the ``./robotwin.yaml`` copy from step 4 so the alignment heads match:

      .. code-block:: yaml

         runner:
           ckpt_path: ./logs/<timestamp>-robotwin_sft_lingbotvlav2/robotwin_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt

         env:
           eval:
             assets_path: ./RoboTwin

         rollout:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               training_config_path: ./robotwin.yaml
               robot_config_path: ./.venv/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: ./.venv/lingbot-vla-v2/assets/norm_stats/robotwin.json

      Export ``ROBOTWIN_PATH`` and launch evaluation:

      .. code-block:: bash

         export ROBOTWIN_PATH=$PWD/RoboTwin
         rlinf eval robotwin_click_bell_lingbotvlav2_sft_eval

      See the :doc:`RoboTwin evaluation guide <../../evaluations/guides/robotwin>` for seed coverage, placement, and video options.

      .. dropdown:: Advanced configuration (optional)

         - **Resume training**: set ``runner.resume_dir`` to a saved ``global_step_N`` directory, keep the full checkpoint (including ``actor/data.pt`` and ``actor/rng.pt``), and use the same ``./robotwin.yaml`` and GPU count (see :doc:`Checkpoint resume <../../guides/resume>`).
         - **Attention backend**: SFT trains with ``flex_cached`` over the full sequence, while PPO and evaluation decode with ``eager`` over the cached prefix.
         - **Next steps**: continue RL post-training with :doc:`LingbotVLA 2.0 RL <lingbotvlav2>`.

         .. warning::

            If you enable ``data.image_augment`` in ``./robotwin.yaml``, set RLinf's ``data.num_workers`` to ``0`` from the start of training so checkpoint resume remains deterministic.

   .. tab-item:: Robbyant R2

      **1. Install**

      Follow :doc:`installation </rst_source/start/installation>` and the installation step in :doc:`LingbotVLA 2.0 <lingbotvlav2>` to prepare and activate the ``lingbotvlav2`` environment on the GPU training node. Before running closed-loop hardware evaluation, set up the robot controller environment following :doc:`Robbyant R2 <r2>`.

      **2. Download**

      Download the Foundation Base and Qwen3-VL tokenizer weights:

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b --local-dir ./lingbot-vla-v2-6b
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct

      The R2 SFT recipe sets ``actor.model.enable_alignment_heads: false`` and trains the flow-matching action objective without auxiliary depth or video teachers.

      **3. Prepare the Data**

      RLinf ships robot feature mappings for both real-robot teleoperation data (:doc:`Robbyant R2 <r2>`) and simulation-collected R2 LeRobot datasets. Both map into the same 14 arm-delta and 2 absolute-gripper channels so checkpoints trained on simulation data also deploy on the physical R2:

      .. list-table::
         :header-rows: 1
         :widths: 26 42 32

         * - Dataset source
           - Robot config template
           - Columns mapped
         * - Real-robot teleoperation
           - ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_robot.yaml``
           - 34-D ``state``, 16-D ``actions`` (or 19-D with base), ``image`` and ``extra_view_image-{0,1}``
         * - Simulation demonstrations
           - ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_sim_robot.yaml``
           - 16-D interleaved ``state`` / ``actions``, ``image`` and ``extra_view_image-{0,1}``

      Copy the template matching your dataset to ``./r2_robot_configs/r2.yaml`` (if your dataset comes from an external exporter with custom column names such as ``observation.state`` or ``observation.images.cam_*``, update ``origin_keys`` in ``./r2_robot_configs/r2.yaml`` accordingly) and compute action-chunked normalization statistics:

      .. code-block:: bash

         mkdir -p ./r2_robot_configs
         cp examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_sim_robot.yaml ./r2_robot_configs/r2.yaml
         PYTHONPATH="$PWD" python toolkits/lerobot/compute_lingbotvlav2_norm_stats.py \
           --dataset-root ./r2_dataset \
           --robot-config ./r2_robot_configs/r2.yaml \
           --output ./r2_robot_configs/r2_norm_stats.json

      Set ``norm_stats`` in ``./r2_robot_configs/r2.yaml`` to the absolute path of ``./r2_robot_configs/r2_norm_stats.json``. For real-robot teleoperation data collected with RLinf, copy ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_robot.yaml`` instead.

      **4. Train**

      Fill in the data and model paths in ``examples/sft/config/realworld_r2_sft_lingbotvlav2.yaml`` (paired with ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_real.yaml``):

      .. code-block:: yaml

         data:
           train_data_paths: ./r2_dataset

         actor:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               config_path: ./.venv/lingbot-vla-v2
               robot_config_root: ./r2_robot_configs

      Launch 8-GPU full-parameter SFT with Muon (32 samples per GPU, global batch size 256, 10,000 updates):

      .. code-block:: bash

         rlinf train realworld_r2_sft_lingbotvlav2

      Checkpoints are written under ``logs/<timestamp>-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/``.

      **5. Evaluate**

      Run open-loop trajectory replay on held-out simulation or real-robot LeRobot episodes using the saved Step 4 checkpoint (``logs/<timestamp>-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt``) to inspect ``MAE(all)``, ``MAE(step1)``, per-joint errors (``summary.json``), and trajectory plots:

      .. code-block:: bash

         CKPT=$(ls -d ./logs/*-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt | tail -n 1)
         PYTHONPATH="$PWD" python toolkits/lerobot/replay_lingbotvlav2.py \
           --dataset ./r2_dataset \
           --ckpt "$CKPT" \
           --model-config examples/embodiment/config/model/lingbotvlav2_r2.yaml \
           --model-path ./lingbot-vla-v2-6b \
           --tokenizer-path ./Qwen3-VL-4B-Instruct \
           --robot-config ./r2_robot_configs/r2.yaml \
           --stats ./r2_robot_configs/r2_norm_stats.json \
           --out ./r2_replay_out \
           --plot

      Before closed-loop execution on the physical R2, run the read-only dry-run probe on live observations (no motion is sent unless ``--execute`` is passed):

      .. code-block:: bash

         CKPT=$(ls -d ./logs/*-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt | tail -n 1)
         python -m toolkits.realworld_check.test_r2_lingbotvlav2 \
           --model-path ./lingbot-vla-v2-6b \
           --tokenizer-path ./Qwen3-VL-4B-Instruct \
           --ckpt "$CKPT" \
           --stats ./r2_robot_configs/r2_norm_stats.json \
           --rounds 5

      Fill in the checkpoint, model, and normalization paths in ``evaluations/realworld/realworld_r2_lingbotvlav2_eval.yaml`` (denoises 50-step chunks, executes the first ``rollout.model.num_action_chunks: 30`` steps, and clips per-step joint motion to ``policy_max_joint_step: 0.03`` rad):

      .. code-block:: yaml

         runner:
           ckpt_path: ./logs/<timestamp>-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt

         rollout:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               stats_path: ./r2_robot_configs/r2_norm_stats.json

      Launch closed-loop R2 evaluation:

      .. code-block:: bash

         export TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas  # Jetson Thor only
         rlinf eval realworld_r2_lingbotvlav2_eval

      .. warning::

         Keep the physical emergency stop within reach during closed-loop R2 evaluation. Update ``task_description`` and ``reset_joint_qpos`` in ``evaluations/realworld/realworld_r2_lingbotvlav2_eval.yaml`` to match your data collection pose.

Visualization and Results
-------------------------

Launch TensorBoard with ``tensorboard --logdir ./logs --port 6006`` to track ``train/l1_loss`` (action loss) and ``train/loss`` (total loss).

The walkthrough above uses Click Bell. For comparison with the upstream Click Alarmclock reference, RLinf trained with the same entry script and recipe on the Alarmclock manifest (8 GPUs, 32 samples per GPU, global batch size 256, seed 42, Muon, 10,000 updates). The table below reports mean losses over updates 9,001–10,000.

.. list-table:: Final 1,000-update mean loss
   :header-rows: 1
   :widths: 50 25 25

   * - Run
     - Action loss
     - Total loss
   * - RLinf
     - 0.005918
     - 0.007775
   * - Upstream reference
     - 0.006710
     - 0.008571

.. figure:: https://raw.githubusercontent.com/RLinf/misc/6301b36457b63ca53effcd661a4cb386df9eacb7/pic/lingbotvlav2_sft_alarmclock_10000_007dffe.png
   :align: center
   :width: 100%
   :alt: Click Alarmclock action and total loss over 10,000 updates, comparing RLinf with the upstream reference.

   Click Alarmclock action loss (top) and total loss (bottom). Solid lines show trailing 100-update means; the faint blue trace shows RLinf per-update loss. The vertical range is 0–0.15, so early values above 0.15 are clipped.

On 1,000 Robbyant R2 Rubik's cube ``twist_top`` demonstrations (904 training and 96 held-out validation episodes across 8 bimanual instructions, 8 × A800 80 GB GPUs, global batch size 256, 10,000 updates, ~6.2–6.5 s/step), open-loop 50-step replay reaches consistent accuracy across training and unseen validation episodes:

.. list-table:: Robbyant R2 SFT and open-loop replay (step 10,000)
   :header-rows: 1
   :widths: 40 20 20 20

   * - Split
     - Episodes
     - ``MAE(all)`` (rad)
     - ``MAE(step1)`` (rad)
   * - Training sample (4 per task)
     - 32
     - 0.0124
     - 0.0124
   * - Held-out validation (12 per task)
     - 96
     - 0.0142
     - 0.0126

These offline metrics verify optimization and trajectory tracking. Use Step 5 closed-loop evaluation to measure task success.

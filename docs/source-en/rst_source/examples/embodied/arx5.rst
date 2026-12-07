ARX X5
======

.. figure:: https://arx-global.us/assets/img/x5.webp
   :align: center
   :width: 80%
   :alt: ARX X5 robot arms

   ARX X5 robot arms. Image: ARX.

Collect dual-arm ARX X5 demonstrations with two PICO controllers and three V4L2 RGB cameras, merge the LeRobot dataset, fine-tune OpenPI π₀.₅ on a GPU host, and evaluate checkpoints on the arms.

Overview
--------

This guide runs dual-arm ARX X5 data collection on an Ubuntu 24.04 robot host and runs OpenPI π₀.₅ supervised fine-tuning and real-world evaluation using a GPU host (single workstation or two-node Ray cluster).

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Robot
      :text-align: center

      2× ARX X5 (``ARX5_beta`` SDK)

   .. grid-item-card:: Teleop & Cameras
      :text-align: center

      PICO dual controllers · 3× V4L2 RGB cameras

   .. grid-item-card:: Workflow
      :text-align: center

      PICO Collect → OpenPI π₀.₅ SFT → Real-World Eval

   .. grid-item-card:: Hardware
      :text-align: center

      Ubuntu 24.04 robot host · 2× CAN adapters · GPU host for SFT & eval

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Description
   * - Observation
     - One 224×224 RGB main view, two 224×224 RGB wrist views, an 18-D dual-arm TCP pose in ``[xyz, rot6d]`` order, and two normalized gripper positions.
   * - Action
     - 20-D absolute target in ``[left_xyz, left_rot6d, left_gripper, right_xyz, right_rot6d, right_gripper]`` order.
   * - Reward
     - PICO ``X`` ends an episode with reward ``1`` (saves in collection, scores success in evaluation); PICO ``A`` ends with reward ``0`` (discards in collection, scores failure in evaluation).
   * - Prompt
     - ``env.eval.override_cfg.task_description`` (recorded in LeRobot metadata during collection and passed to the policy during evaluation).

Hardware and Safety
-------------------

Connect both ARX X5 arms through dedicated CAN adapters, plug in the overhead and two wrist V4L2 RGB cameras, and pair the PICO headset with both controllers following :ref:`PICO / XRoboToolkit setup <pico-software-setup>` so the APK tracks both hands.

.. warning::

   Keep an emergency stop within reach and clear the dual-arm workspace before enabling either arm. Verify both arms sit in a safe starting pose, check cable slack across full reach, and confirm the reset path is unobstructed before launching collection.

Follow the `ARX5_beta instructions <https://github.com/ARXroboticsX/ARX5_beta/blob/main/readme.md>`_ to run ``ARX_CAN_doctor``, map the left and right arms to ``can1`` and ``can3``, and bring both CAN interfaces up before launching RLinf.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: 1. Install & Hardware Check

      **Install RLinf and the ARX5_beta SDK:** install the ``arx5`` runtime (dependencies in ``requirements/embodied/envs/arx5.txt``), clone `ARXroboticsX/ARX5_beta <https://github.com/ARXroboticsX/ARX5_beta>`_ (whose root provides the ``bimanual`` package), and add it to ``PYTHONPATH`` in every session:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env arx5 && source .venv/bin/activate
         export PYTHONPATH="/path/to/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"

      **Identify stable V4L2 camera paths** and update ``examples/embodiment/config/collect_data_dual_arx5.yaml`` with your CAN interfaces, camera paths, and any needed clockwise ``camera_rotations`` (``0`` / ``90`` / ``180`` / ``270``):

      .. code-block:: bash

         ls -l /dev/v4l/by-path/

      .. code-block:: yaml

         left_can_port: can1  # Left arm CAN interface
         right_can_port: can3  # Right arm CAN interface
         arm_type: 0  # X5-2023 model
         camera_fps: 30  # Frame rate supported by all three cameras
         base_camera_serials: ['/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2.4:1.0-video-index0']
         left_camera_serials: ['/dev/v4l/by-path/pci-0000:00:14.0-usb-0:7:1.0-video-index0']
         right_camera_serials: ['/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2.3:1.0-video-index0']
         camera_rotations: {base_0_rgb: 180}

   .. tab-item:: 2. Collect & Merge Dataset

      **Set episode count, rate, and prompt** in ``examples/embodiment/config/collect_data_dual_arx5.yaml``:

      .. code-block:: yaml

         runner:
           num_data_episodes: 50
         env:
           eval:
             override_cfg:
               step_frequency: 30
               task_description: Pick and place the objects with both arms.
             data_collection:
               fps: 30

      **Collect demonstrations** from the repository root (with ``.venv`` active and ``ARX5_beta`` on ``PYTHONPATH``):

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh collect_data_dual_arx5

      **PICO button controls:** after both arms reset, press **B** to start recording, **X** to end and save a successful episode, or **A** to end and discard a failed attempt.

      **Merge shards and export MP4 previews** from the latest run (raw shards live under ``logs/<timestamp>-collect_data_dual_arx5/collected_data/lerobot_dataset/rank_0/id_0/``):

      .. code-block:: bash

         RUN=$(ls -td logs/*-collect_data_dual_arx5 | head -n 1)

         python -m toolkits.lerobot.merge_lerobot_datasets \
             --source-dir "$RUN/collected_data" \
             --output-dir "$RUN/lerobot_merged"

         python -m toolkits.lerobot.visualize_lerobot_dataset \
             --dataset-path "$RUN/lerobot_merged" \
             --output-dir "$RUN/formatted_samples" \
             --export-mp4 --mp4-fps 30

   .. tab-item:: 3. Train OpenPI

      **1. Install on the GPU host**

      Clone RLinf and install the ARX5 OpenPI environment on the GPU host (80 GB GPU memory recommended with ``no_shard``):

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env arx5 --model openpi && source .venv/bin/activate

      **2. Copy the merged dataset and compute normalization stats**

      Copy the merged dataset from the robot host to the GPU host (or point ``ARX5_DATASET`` at shared storage), then compute ``norm_stats.json`` with ``pi05_dualarx5_tcp_rot6d`` before converting base weights. Replace the SSH user, host IP, and source path below with your robot host details:

      .. code-block:: bash

         mkdir -p ./arx5-data
         scp -r 'user@192.168.1.20:~/RLinf/logs/arx5_run/lerobot_merged' ./arx5-data/lerobot_merged
         export ARX5_DATASET="$(realpath ./arx5-data/lerobot_merged)"
         python -m toolkits.lerobot.calculate_norm_stats \
             --config-name pi05_dualarx5_tcp_rot6d \
             --repo-id "$ARX5_DATASET"

      **3. Convert π₀.₅ base weights to FP32**

      Download the official JAX ``pi05_base`` weights and convert them to RLinf OpenPI FP32 format with ``--action-horizon 20`` (see :doc:`sft_openpi` for FP32 master-weight alignment and EMA details):

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
             --input-model ./checkpoints/jax/pi05_base \
             --input-norm-stats "$ARX5_DATASET/norm_stats.json" \
             --output-model ./pi05_base_openpi \
             --output-norm-stats ./pi05_base_openpi/arx5/norm_stats.json \
             --action-dim 32 --action-horizon 20 --max-token-len 200

      **4. Launch OpenPI SFT**

      Run SFT from the repository root on the GPU host (saves a checkpoint every 1,000 steps up to ``global_step_30000``):

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh realworld_sft_openpi_dual_arx5_tcp_rot6d \
             data.train_data_paths="$ARX5_DATASET" \
             runner.logger.log_path=./logs/arx5_sft \
             actor.model.model_path=./pi05_base_openpi \
             actor.model.openpi_data.norm_stats_path="$ARX5_DATASET/norm_stats.json"

      .. dropdown:: Optional tuning (48 GB GPU / discrete state)

         - **48 GB GPU memory:** keep FP32 master weights, lower ``actor.micro_batch_size``, enable ``gradient_checkpointing``, or use ``full_shard`` across multiple GPUs (see :doc:`sft_openpi`).
         - **State-conditioned π₀.₅:** pass ``actor.model.openpi.discrete_state_input=true`` during training and ``rollout.model.openpi.discrete_state_input=true`` during evaluation.

   .. tab-item:: 4. Evaluate on Robot

      Update the CAN ports, V4L2 camera paths, and any ``camera_rotations`` from Tab 1 in ``evaluations/realworld/realworld_dual_arx5_openpi_pi05_eval.yaml``. Keep PICO tracking active and the emergency stop within reach before starting rollout. The config defaults to ``cluster.num_nodes: 1`` (auto-starts Ray) for a single GPU workstation wired to both arms.

      Single-workstation runs require the ``--env arx5 --model openpi`` environment from Tab 3 with ``ARX5_beta`` on ``PYTHONPATH``. If you split robot control and GPU inference across two hosts as in Tabs 1 and 3, start the two-node Ray cluster in the dropdown below first.

      Point ``ARX5_SFT_CHECKPOINT`` to the checkpoint step you want to evaluate (replace ``global_step_30000`` with your chosen step), match ``ARX5_NORM_STATS`` and ``ARX5_TASK_DESCRIPTION`` to training, and launch:

      .. code-block:: bash

         export ARX5_SFT_CHECKPOINT="$(realpath ./logs/arx5_sft/dual_arx5_tcp_rot6d_openpi_sft/checkpoints/global_step_30000/actor/model_state_dict/full_weights.pt)"
         export ARX5_NORM_STATS="$(realpath ./arx5-data/lerobot_merged/norm_stats.json)"
         export ARX5_TASK_DESCRIPTION="Pick and place the objects with both arms."
         bash evaluations/run_eval.sh realworld_dual_arx5_openpi_pi05_eval

      On the PICO controllers, press **B** to start an episode, **X** to score a success, or **A** to score a failure. The terminal prints the scored success rate. Press Ctrl+C to request shutdown and wait for both arms to park before exiting.

      .. dropdown:: Two-node Ray evaluation (optional)

         To split GPU rollout (rank 0) and ARX X5 control (rank 1) across two hosts, set ``cluster.num_nodes: 2`` and move the ``arx5`` node group (``node_ranks: 1``) and its hardware config (``node_rank: 1``) to rank 1 in the eval YAML (see :doc:`../../guides/realworld_robot`).

         Activate ``.venv`` on both hosts, export ``ARX5_beta`` on ``PYTHONPATH`` on the robot host, and start Ray before launching evaluation on the GPU host:

         .. code-block:: bash

            # GPU host (rank 0; replace with your GPU host IP)
            export RLINF_NODE_RANK=0
            ray start --head --port=6379 --node-ip-address=192.168.1.10

            # Robot host (rank 1; replace with your ARX5_beta path and host IPs)
            export PYTHONPATH="$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
            export RLINF_NODE_RANK=1
            ray start --address=192.168.1.10:6379 --node-ip-address=192.168.1.20

         Confirm ``ray status`` on the GPU host lists both nodes before launching (see :doc:`../../guides/multi_node` for multi-NIC settings).

   .. tab-item:: 5. Online DAgger

      Start from a verified SFT checkpoint, let the model run the task, and use PICO to correct its actions. Successful episodes supply human intervention windows for training. The example uses two hosts: a GPU host for training and inference, and a robot host for the arms, cameras, and PICO.

      Use the same RLinf revision on both hosts. Install the robot-host environment from tab 1 and the GPU-host environment from tab 3, then start Ray using the commands in tab 4’s “Two-node Ray evaluation” dropdown. The DAgger YAML already assigns both nodes; no placement changes are needed. Set the CAN ports, camera paths, and rotations in ``examples/embodiment/config/realworld_dual_arx5_dagger_openpi.yaml``. Match the checkpoint, normalization statistics, and task description to SFT. For a model trained with state input, also set ``actor.model.openpi.discrete_state_input=true``.

      Set the three ``ARX5_`` environment variables used for evaluation above, then launch on the GPU host:

      .. code-block:: bash

         bash examples/embodiment/run_realworld_async.sh realworld_dual_arx5_dagger_openpi

      After the arms reset and PICO calibration finishes, press **B** to start. Hold either controller's grip button to take over its arm and release it to return control to the model. Press **X** for success or **A** for failure. The arms reset after each episode and wait for the next **B** press.

      This example enables smooth intervention by default (``env.train.smooth_intervene: true``), which requires ``runner.enable_decoupled_mode: false``. Holding intervention through the end of a chunk skips the next model inference and continues responding to the controllers. When switching hands, briefly overlap the grip buttons to avoid returning control to the model. Taking over after releasing both grips can wait for the current model request to finish. Data delivery at collection-round boundaries can also pause control.

      The defaults retain successful episodes and train only on action windows whose non-padding frames are all marked as human intervention. Completed episodes are delivered after each round of 1,000 action steps, so pressing **X** does not immediately add data to training. Waiting for the next **B** press can also delay delivery.

      Adjust these settings for the task length and available GPU memory:

      .. list-table::
         :header-rows: 1
         :widths: 55 45

         * - Setting
           - Default and meaning
         * - ``actor.micro_batch_size`` / ``actor.global_batch_size``
           - 8 / 256
         * - ``actor.optim.lr`` / ``actor.optim.lr_warmup_steps``
           - 5e-5 / 80; constant learning rate after warmup
         * - ``algorithm.dagger.online_lerobot.min_frames``
           - Start training at 2,000 eligible samples
         * - ``algorithm.dagger.online_lerobot.rolling_lerobot_window_size``
           - Keep the latest 30,000 training samples
         * - ``runner.weight_sync_interval`` / ``runner.save_interval``
           - Sync weights and save a checkpoint every 20 training steps

      Check ``train/dagger/actor_loss`` and ``train/lerobot_dataset/logical_samples`` in TensorBoard to confirm that training receives data. Received episodes are archived under ``online_lerobot`` in the run's log directory, and checkpoints under ``checkpoints`` in the experiment directory. Use a separate log directory for each run.

      Press Ctrl+C to request a stop. The program requests cooperative shutdown of the training environments and waits for the active environment call to finish before closing the robot. Check that completed data has been saved before exiting; undelivered episodes are not guaranteed to reach disk.

Results and Troubleshooting
---------------------------

Merged datasets write to ``$RUN/lerobot_merged`` and per-frame images, metadata, and MP4 previews write to ``$RUN/formatted_samples``. Inspect the exported MP4 videos before training to verify camera orientation and task quality. Monitor SFT progress with ``tensorboard --logdir ./logs/arx5_sft --port 6006``, and see :doc:`../../reference/metrics` and :doc:`../../evaluations/guides/realworld` for metric definitions and standalone evaluation options.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - Fix
   * - OpenCV reports ``Could not open V4L2 camera``
     - Check ``ls -l /dev/video*`` and ``id -nG``, run ``sudo usermod -aG video "$USER"``, log out and back in, and open a new shell so workers inherit the ``video`` group.
   * - ``ModuleNotFoundError: No module named 'bimanual'``
     - Export ``PYTHONPATH="/path/to/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"`` before launching collection or evaluation (and before ``ray start`` on the robot host).
   * - Camera view appears rotated or upside down
     - Set clockwise ``camera_rotations`` (``0`` / ``90`` / ``180`` / ``270``) for that view in ``collect_data_dual_arx5.yaml``.
   * - CAN interface fails to open or arms stay unresponsive
     - Re-run ``ARX_CAN_doctor`` from ``ARX5_beta`` and verify ``can1`` and ``can3`` are up and match ``left_can_port`` / ``right_can_port``.

UR5e Setup and Control
======================

Collect SpaceMouse demonstrations on a UR5e, fine-tune OpenPI π₀.₅,
evaluate the policy, and correct its actions online with HG-DAgger.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Robot
      :text-align: center

      UR5e · Robotiq 2F-85

   .. grid-item-card:: Sensors and Teleoperation
      :text-align: center

      Orbbec Femto Bolt RGB · SpaceMouse

   .. grid-item-card:: Workflow
      :text-align: center

      LeRobot collection · OpenPI π₀.₅ SFT · Evaluation · HG-DAgger

   .. grid-item-card:: Hardware
      :text-align: center

      Linux robot workstation · NVIDIA GPU for training and inference

| **Prerequisites:** Connect the devices above and a physical keyboard to the Linux robot workstation. Connect the Robotiq gripper by USB–RS485 and make the UR5e controller reachable from the workstation. See :doc:`Installation </rst_source/start/installation>` for system prerequisites.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Format
   * - Observation
     - The ``main`` RGB image and a seven-value state: gripper width, XYZ position, and xyz Euler angles relative to the TCP pose measured at reset. Width and position are in metres and angles are in radians.
   * - Action
     - Seven normalized values: XYZ and roll/pitch/yaw increments in the current tool frame, followed by the gripper command. By default, values at or below −0.5 close the gripper and values at or above +0.5 open it.
   * - Reward
     - The operator labels the episode outcome. SFT learns from successful demonstrations.
   * - Prompt
     - Set ``task_description`` to describe the task. Use the same instruction for collection and evaluation.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: 1. Setup and Hardware Check

      **Install.** On each host, clone RLinf and activate the UR5e and OpenPI environment:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env ur5e && source .venv/bin/activate

      **Check the controller.** Set the TCP and payload in PolyScope and
      follow the `ur_rtde controller setup guide <https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/environment_setup.html>`_.
      The robot workstation needs network access to the Dashboard (29999),
      Primary and Secondary (30001 and 30002), real-time (30003), and RTDE
      (30004) services. A control session requires Remote Control and a
      controller in NORMAL / RUNNING state.

      An optional check with mock devices verifies that RLinf can construct
      the robot and read its expected observations without hardware:

      .. code-block:: bash

         python -m toolkits.realworld_check.check_robot_parts UR5e --mock \
           --arg robot_ip=192.168.56.101 --arg node_rank=0

      To read controller feedback without opening a control session,
      replace the example IP with your controller's address:

      .. code-block:: bash

         python -m toolkits.realworld_check.test_ur_controller \
           --robot-ip 192.168.56.101 --receive-only --frequency 10 --samples 10

      The check prints ten RTDE samples. To get the xyz Euler pose used by
      the configuration, run the same tool with ``--read-only`` in place
      of ``--receive-only`` and record its ``TCP pose (m, xyz Euler rad)``
      line. This opens an exclusive control session and sends no position
      targets.

      **Check the Orbbec RGB stream.** Follow the
      serial-number and RGB checks in the
      :doc:`Orbbec camera guide <franka_orbbec>`. If Linux cannot open the camera, apply
      the udev rules in the
      `Orbbec Linux device permissions guide <https://orbbec.github.io/pyorbbecsdk/en/source/2_installation/registration_script.html>`_.
      The UR5e installer already provides the camera SDK.

      .. dropdown:: URSim and servo timing

         For controller checks, configure URSim e-Series as UR5. Follow the
         `URSim networking instructions <https://github.com/UniversalRobots/Universal_Robots_Client_Library/blob/master/doc/setup/ursim_docker.rst>`_
         to expose the controller interfaces. Use the
         `ur_rtde real-time setup guide <https://sdurobotics.gitlab.io/ur_rtde/pages/core_concepts/guides/realtime_setup.html>`_
         to validate servo timing on the robot workstation under load.

   .. tab-item:: 2. Teleoperation and Collection

      Set the hardware, camera mapping, and episode count in
      ``examples/embodiment/config/realworld_ur5e_collect_data.yaml``. Set the
      task, reset pose, and limits under ``override_cfg`` in the shared
      environment configuration,
      ``examples/embodiment/config/env/realworld_ur5e_collect.yaml``.

      .. list-table::
         :header-rows: 1
         :widths: 37 63

         * - What to set
           - Value
         * - Controller and gripper
           - The UR5e IP in ``robot_ip`` and the USB–RS485 device path in ``gripper_connection``.
         * - Camera
           - Use the same serial number in ``camera_serials`` and in ``env.eval.override_cfg.camera_names``, which maps the serial number to ``main``.
         * - Reset and workspace
           - Fill ``reset_ee_pose``, ``ee_pose_limit_min``, and ``ee_pose_limit_max`` as [x, y, z, rx, ry, rz] in the robot base frame, in metres and xyz Euler radians. Choose a reset pose inside the configured limits.
         * - Task
           - Set ``task_description`` to the instruction for the task and ``runner.num_data_episodes`` to the desired number of successful episodes.

      .. dropdown:: Camera, input device, and reset options

         To check framing on a desktop, enable ``env.eval.override_cfg.enable_camera_player``.
         Use ``camera_crop_regions`` to adjust the crop. Collection
         records 224 × 224 RGB images by default. Keep the collection rate
         and dataset FPS consistent if you change either setting.

         Give the runtime user access to the SpaceMouse, camera, serial
         adapter, and keyboard. Select the keyboard explicitly with
         ``env.eval.keyboard_device`` if discovery picks the wrong device.
         The collector listens to the physical device through Linux evdev.

         Collection leaves the gripper as-is on reset by default.
         Enable ``open_gripper_on_reset`` to release it before TCP return.

      .. warning::

         The Robotiq gripper can move during activation, and collection moves
         the arm to its reset pose at startup. Clear the workspace, check the
         return path, and keep the emergency stop within reach.

      Launch collection from the repository root:

      .. code-block:: bash

         rlinf collect realworld_ur5e_collect_data

      Move the SpaceMouse puck to translate or rotate the TCP. The left
      button closes the gripper and the right button opens it. On the
      keyboard, press **a** to start, **b** to mark a segment,
      and **c** to save a successful episode. Press **a** again to discard
      the active recording.

      The TCP returns to the configured pose after each saved
      episode. Restore the task objects before starting another recording.
      The single-environment dataset is under ``lerobot_dataset/rank_0/id_0/`` in the run log directory.
      Inspect one episode before recording the full dataset.

   .. tab-item:: 3. SFT and Evaluation

      **Prepare data and weights.** Copy the dataset to ``./data/ur5e_dataset`` on the training host.
      Check that it contains ``data/`` and ``meta/info.json``, then compute normalization
      statistics from the repository root:

      .. code-block:: bash

         HF_LEROBOT_HOME="$PWD" python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_ur5e --repo-id data/ur5e_dataset

      For this example the statistics file is
      ``./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json``. Use the actual
      path printed by the tool if you changed the dataset location.

      Use the ``gsutil`` download command in **3. Convert official JAX weights to FP32**
      in the **LIBERO (π₀.₅ / π₀)** tab of :doc:`OpenPI SFT <sft_openpi>`.

      Before running the conversion command, pass the statistics computed above to ``--input-norm-stats`` and set
      ``--output-norm-stats ./pi05_base_openpi/data/ur5e_dataset/norm_stats.json``.
      Use ``--action-horizon 20`` and keep the example's action dimension (32),
      token limit (200), and output model directory (``./pi05_base_openpi``).

      **Train.** Set the batch size and GPU placement for your training
      host in ``examples/sft/config/realworld_ur5e_sft_openpi_pi05.yaml``.
      Pass the three local paths at launch:

      .. code-block:: bash

         rlinf train realworld_ur5e_sft_openpi_pi05 \
           data.train_data_paths="$PWD/data/ur5e_dataset" \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      Checkpoints are saved under
      ``ur5e_openpi_sft/checkpoints/`` in the timestamped training log directory.

      **Evaluate.** On the robot workstation, copy the selected checkpoint
      directory and the same statistics file. Place the checkpoint under
      ``./checkpoints/ur5e_openpi_sft/`` and replace the example step number
      in the command with the saved step. Use the same relative statistics
      path as on the training host. Fill in the hardware and task in
      ``evaluations/realworld/realworld_ur5e_openpi_pi05_eval.yaml``.
      Evaluation inherits the reset pose and limits from the shared
      environment configuration above. Keep the camera view, action scales,
      and control rate aligned with collection. The evaluation template opens
      the gripper before TCP reset.

      Check the reset path and keep the robot stop controls within reach
      before starting evaluation:

      .. code-block:: bash

         rlinf eval realworld_ur5e_openpi_pi05_eval \
           rollout.model.model_path=./checkpoints/ur5e_openpi_sft/global_step_30000 \
           rollout.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      Press **a** on the physical keyboard to start the policy,
      **c** for success, or **b** for failure. Either outcome ends the
      episode and returns the TCP to its reset pose. Restore the task
      objects before the next trial. Press Ctrl-C to exit.

   .. tab-item:: 4. Online HG-DAgger

      Set up a :doc:`two-node Ray cluster <../../guides/multi_node>`. Rank 0 trains
      the action expert. Rank 1 runs the policy and controls the UR5e. Use the
      same paths for the SFT checkpoint and normalization statistics on both nodes.

      In ``examples/embodiment/config/realworld_ur5e_hg_dagger_openpi.yaml``,
      reuse the hardware and task settings from evaluation. If needed, set
      ``env.train.keyboard_device`` to the keyboard path on rank 1. The gripper
      opens before the arm returns home. Check the reset path and launch on rank 0.

      .. code-block:: bash

         rlinf train --async realworld_ur5e_hg_dagger_openpi \
           actor.model.model_path=./checkpoints/ur5e_openpi_sft/global_step_30000 \
           actor.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      Press **a** to start the policy. Press the left SpaceMouse button to take
      over and the right button to open or close the gripper. Press the left
      button again to return control. The arm holds still until the next
      action chunk arrives.

      Press **b** to discard a failure or **c** to mark success. The arm resets
      and waits for **a**.

      After each rollout round, rank 0 saves successful episodes to
      ``online_lerobot/`` in the run's log directory. Training can start with
      one 10-step window in which you controlled every step except padding.
      In TensorBoard, ``train/lerobot_dataset/logical_samples`` shows how many
      windows qualify.

Results and Troubleshooting
---------------------------

Open TensorBoard to follow training loss. See
:doc:`Training Metrics <../../reference/metrics>` for metric definitions.

.. code-block:: bash

   tensorboard --logdir ./logs

Evaluation saves video under the run's log directory. Play it back to
check the task outcome and camera framing.
See the :ref:`real-world evaluation configuration reference <realworld-eval-config>`
for the shared launcher settings.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - What to check
   * - The camera is missing
     - Verify its serial number and Linux permissions with the standalone Orbbec RGB check.
   * - The keyboard does not respond
     - Verify the selected input device and its evdev access permissions.
   * - Evaluation cannot load the policy
     - Check that the chosen checkpoint contains ``actor/model_state_dict/full_weights.pt`` and that the statistics path points to the file used in SFT.

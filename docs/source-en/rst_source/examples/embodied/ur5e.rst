UR5e Setup and Control
======================

Collect SpaceMouse demonstrations on a UR5e, fine-tune OpenPI π₀.₅,
and evaluate the trained policy on the robot.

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

      LeRobot collection · OpenPI π₀.₅ SFT and evaluation

   .. grid-item-card:: Hardware
      :text-align: center

      Linux robot workstation · NVIDIA GPU for SFT and evaluation

| **Prerequisites:** Connect the devices above and a physical keyboard or a/b/c pedal to the Linux robot workstation. Connect the Robotiq gripper by USB–RS485 and make the UR5e controller reachable from the workstation. Use an NVIDIA GPU on each host that runs SFT or evaluation. See :doc:`Installation </rst_source/start/installation>` for system prerequisites.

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
     - Seven normalized values: XYZ and roll/pitch/yaw increments in the current tool frame, followed by the gripper command. A negative gripper value closes the jaws and a positive value opens them.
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

         git clone https://github.com/RLinf/RLinf.git
         cd RLinf
         bash requirements/install.sh embodied --model openpi --env ur5e
         source .venv/bin/activate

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
         adapter, and keyboard or pedal. Select the keyboard explicitly with
         ``env.eval.keyboard_device`` if discovery picks the wrong device.
         The collector listens to the physical device through Linux evdev.

         Collection leaves the gripper as-is on reset by default.
         Enable ``open_gripper_on_reset`` to release it before TCP return.
         Confirm the reset path and clear the space around the fingers before
         connecting the gripper, which can move during activation.

      Launch collection from the repository root:

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_ur5e_collect_data

      Move the SpaceMouse puck to translate or rotate the TCP. The left
      button closes the gripper and the right button opens it. On the
      keyboard or pedal, press **a** to start, **b** to mark a segment,
      and **c** to save a successful episode. Press **a** again to discard
      the active recording.

      The TCP returns to the configured pose at startup and after each saved
      episode. Restore the task objects before starting another recording.
      The run writes ``lerobot_dataset/`` under its timestamped log directory.
      Inspect one episode before recording the full dataset.

   .. tab-item:: 3. SFT and Evaluation

      **Prepare data and weights.** On the training host, copy the recorded
      LeRobot directory to ``./data/ur5e_dataset`` and compute normalization
      statistics from the repository root:

      .. code-block:: bash

         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_ur5e --repo-id data/ur5e_dataset

      For this example the statistics file is
      ``./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json``. Use the actual
      path printed by the tool if you changed the dataset location.

      Follow **Download and Convert** in the **BEHAVIOR-1K** tab of
      :doc:`OpenPI SFT <sft_openpi>` to download and convert the π₀.₅ base
      weights. Pass the UR5e statistics to ``--input-norm-stats`` and set
      ``--action-horizon 20``. Keep action dimension ``32``,
      max token length ``200``, and output directory ``./pi05_base_openpi``.

      **Train.** Set the batch size and GPU placement for your training
      host in ``examples/sft/config/realworld_ur5e_sft_openpi_pi05.yaml``.
      Pass the three local paths at launch:

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh realworld_ur5e_sft_openpi_pi05 \
           data.train_data_paths=./data/ur5e_dataset \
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

         bash evaluations/run_eval.sh realworld realworld_ur5e_openpi_pi05_eval \
           rollout.model.model_path=./checkpoints/ur5e_openpi_sft/global_step_30000 \
           rollout.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      Press **a** on the physical keyboard or pedal to start the policy,
      **c** for success, or **b** for failure. Either outcome ends the
      episode and returns the TCP to its reset pose. Restore the task
      objects before the next trial. Press Ctrl-C to exit.

Results and Troubleshooting
---------------------------

Open TensorBoard to follow training loss. See
:doc:`Training Metrics <../../reference/metrics>` for metric definitions.

.. code-block:: bash

   tensorboard --logdir ./logs

Evaluation saves video under the run's log directory. Play it back to
check the task outcome and camera framing.
See the :ref:`real-world evaluation configuration reference <realworld-eval-configs>`
for the shared launcher settings.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - What to check
   * - The camera is missing
     - Verify its serial number and Linux permissions with the standalone Orbbec RGB check.
   * - The keyboard or pedal does not respond
     - Verify the selected input device and its evdev access permissions.
   * - Evaluation cannot load the policy
     - Check that the chosen checkpoint contains ``actor/model_state_dict/full_weights.pt`` and that the statistics path points to the file used in SFT.

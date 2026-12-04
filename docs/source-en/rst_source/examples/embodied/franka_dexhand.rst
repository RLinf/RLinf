Franka Dexterous Hand
=====================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/dexhand.jpg
   :align: center
   :width: 80%

   Franka arm paired with a Ruiyan five-finger dexterous hand for real-world manipulation.

Overview
--------

Run teleoperation, multi-view reward training, demonstration collection, and asynchronous RLPD on a Franka arm fitted with a Ruiyan five-finger dexterous hand. You reuse the two-node Franka cluster layout and switch the end effector, SpaceMouse plus data-glove teleoperation input, 12-D action space, and multi-view reward configuration.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Robot
      :text-align: center

      Franka Emika Panda + Ruiyan 5-Finger Hand

   .. grid-item-card:: Sensors & Teleop
      :text-align: center

      Multi-View RealSense · SpaceMouse · Data Glove

   .. grid-item-card:: Workflow
      :text-align: center

      Reward Labels → Reward Model → Demos → RLPD

   .. grid-item-card:: Hardware
      :text-align: center

      Controller Node + NVIDIA GPU Node

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 34 46

   * - Stage
     - Config
     - Description
   * - Reward labels
     - ``dexhand_reward_model``
     - Collect multi-view success and failure frames using SpaceMouse right-button labeling (:doc:`dexhand_collection`).
   * - Reward model
     - ``dexhand_reward_training``
     - Train a multi-view ResNet reward model over ordered camera views (:doc:`dexhand_collection`, :doc:`franka_reward_model`).
   * - Demo collection
     - ``realworld_collect_dexhand_data``
     - Collect demonstrations with SpaceMouse, data glove, and reward-model confirmation (:doc:`dexhand_collection`).
   * - Online RLPD
     - ``realworld_dexpnp_rlpd_cnn_async``
     - Train a CNN policy asynchronously with 12-D arm and hand actions and multi-view rewards.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Field
     - Description
   * - Observation
     - Multi-view RealSense RGB frames (for example ``wrist_1`` and ``global``), arm proprioception, and measured 6-DoF Ruiyan hand positions.
   * - Action
     - 6-D Franka arm Cartesian motion plus 6-D normalized Ruiyan finger targets in ``[0, 1]`` (thumb rotation, thumb bend, index, middle, ring, pinky).
   * - Reward
     - Multi-view ResNet reward model (``reward.model.camera_keys``) with ``standalone_realworld`` or target-pose completion.
   * - Prompt
     - Task instruction defined in ``examples/embodiment/config/env/realworld_dex_pnp.yaml``.

Hardware and Safety
-------------------

You need a Franka arm fitted with a Ruiyan five-finger dexterous hand over USB serial, a compatible PSI data glove, a SpaceMouse, Intel RealSense cameras, a Franka control node, and an NVIDIA GPU training node. Complete the base Franka firmware check, real-time kernel setup, FCI activation, and two-node Ray cluster setup in :doc:`franka`.

.. warning::

   Keep the emergency stop within reach and supervise every hardware run. Clear the workspace, verify read and write permission on the hand and glove serial ports (``/dev/ttyUSB*`` and ``/dev/ttyACM*``), and set conservative finger limits before starting teleoperation or autonomous RL.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: Franka + Ruiyan Hand

      **1. Install**

      Install the ``franka`` environment on both the Franka control node and the GPU training node. This installs the external ``RLinf-dexterous-hands[glove]>=0.2.0`` package, which provides the decoupled glove driver, retargeting pipeline, and Ruiyan measured-feedback APIs:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env franka && source .venv/bin/activate

      If you reuse an older ``franka`` environment, upgrade the external hand package so the decoupled pipeline and feedback pacing options are available:

      .. code-block:: bash

         pip install -U "RLinf-dexterous-hands[glove]>=0.2.0"

      The Franka arm backend defaults to ``franky``. To run on ROS Noetic with ``serl_franka_controllers``, install the ``franka-ros`` environment on the control node per :doc:`franka` and set ``backend: franka_ros`` under ``cluster.node_groups[*].hardware.configs[*]``.

      **2. Verify hardware and configure teleoperation**

      Put the Franka arm into programming mode, move it to the task target pose, unlock FCI in Franka Desk, and run the controller check (enter ``getpos_euler`` at the prompt; add ``--backend franka_ros`` if you use the ROS backend):

      .. code-block:: bash

         python -m toolkits.realworld_check.test_franka_controller \
           --robot-ip ROBOT_IP \
           --end-effector-type ruiyan_hand \
           --hand-port /dev/ttyUSB0

      Declare the Ruiyan hand under ``cluster.node_groups[*].hardware.configs[*]``:

      .. code-block:: yaml

         cluster:
           node_groups:
             - label: franka
               node_ranks: 1
               hardware:
                 type: Franka
                 configs:
                   - robot_ip: ROBOT_IP
                     node_rank: 1
                     # backend: franka_ros  # Optional: defaults to franky
                     end_effector_type: ruiyan_hand
                     end_effector_config: {port: /dev/ttyUSB0, require_feedback: true}

      Configure ``teleop`` and ``glove_config`` under ``env.train`` or ``env.eval``:

      .. code-block:: yaml

         env:
           train:
             teleop:
               - spacemouse: {left_button_mode: toggle}
               - glove
             glove_config:
               pipeline_config:
                 glove: {type: psiglove_2, side: left, port: /dev/ttyACM0, baudrate: 115200}
                 retargeting: {type: channel_linear}
                 hand: {type: ruiyanhand, side: left}
               release_behavior: policy
               intervention_mode: relative

      ``pipeline_config`` accepts either an inline mapping (shown above) or the path to a YAML file containing the independent ``glove``, ``retargeting``, and ``hand`` sections. The package bundles ``builtin:psiglove_1_ruiyan_left`` and ``builtin:psiglove_2_ruiyan_left``. The ``psiglove_2`` calibration holds reference ADC endpoints measured on one glove; copy the config and re-measure ``retargeting.mapping_file`` for your own glove.

      During teleoperation, the SpaceMouse puck drives 6-D arm motion and the data glove drives 6-D finger articulation:

      - **Left button**: gates hand intervention. With ``left_button_mode: hold`` (default), holding the button engages glove control; with ``left_button_mode: toggle``, each click latches intervention on or off.
      - **Right button**: labels positive frames during reward collection when ``right_button_labels_only: true``, or terminates the current episode as a manual failure when ``right_button_ends_episode: true``.

      **3. Collect data and launch online RLPD**

      Follow :doc:`dexhand_collection` to collect multi-view reward frames, review and crop the dataset, train the multi-view ResNet reward model, and collect expert demonstrations.

      ``realworld_dexpnp_rlpd_cnn_async.yaml`` uses **2 nodes** (``cluster.num_nodes: 2``: GPU training node as rank 0, Franka control node as rank 1). Set your robot IP, serial ports, camera serials, demo buffer path, and trained multi-view reward checkpoint (with matching ``reward.model.camera_keys`` and ``reward.standalone_realworld: True``), start the two-node Ray cluster per :doc:`franka`, and launch training on the GPU head node:

      .. code-block:: bash

         bash examples/embodiment/run_realworld_async.sh realworld_dexpnp_rlpd_cnn_async

      When ``reward.model.camera_keys`` is set, RLinf automatically forwards those ordered camera names to the environment as ``reward_camera_keys`` so reward inference reads the same views used in training.

      .. dropdown:: Advanced configuration (optional)

         **Shipped config files**

         .. list-table::
            :header-rows: 1
            :widths: 52 48

            * - Config
              - Purpose
            * - ``examples/reward/config/dexhand_reward_model.yaml``
              - Multi-view SpaceMouse right-button reward frame collection with episode-level splits.
            * - ``examples/reward/config/dexhand_reward_training.yaml``
              - Multi-view ResNet reward model training over ``camera_keys``.
            * - ``examples/embodiment/config/realworld_collect_dexhand_data.yaml``
              - Demonstration collection with Ruiyan hand, glove teleoperation, reward confirmation, and optional cross-node sync.
            * - ``examples/embodiment/config/realworld_dexpnp_rlpd_cnn_async.yaml``
              - Two-node asynchronous RLPD CNN training with multi-view reward inference and left-button gated intervention.
            * - ``examples/embodiment/config/env/realworld_dex_pnp.yaml``
              - Dexterous pick-and-place environment defaults (``main_image_key: wrist_1``).

         **Full hand and glove tuning example**

         .. code-block:: yaml

            end_effector_config:
              port: /dev/ttyUSB0
              baudrate: 460800
              motor_ids: [1, 2, 3, 4, 5, 6]
              default_velocity: 2000
              default_current: 800
              default_state: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
              command_interval_s: 0.001
              require_feedback: true

            glove_config:
              pipeline_config: builtin:psiglove_2_ruiyan_left
              frequency: 60
              joint_lower_limits: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
              joint_upper_limits: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
              max_delta_per_step: 0.1
              release_behavior: hold
              intervention_mode: relative

         **Hand and glove configuration keys**

         .. list-table::
            :header-rows: 1
            :widths: 30 70

            * - Key
              - Effect
            * - ``command_interval_s``
              - Delay in seconds between per-motor serial commands (default ``0.001``).
            * - ``require_feedback``
              - Fail fast when any motor feedback is missing or stale (default ``false``).
            * - ``joint_lower_limits`` / ``joint_upper_limits``
              - Six normalized per-joint bounds in ``[0, 1]`` applied to retargeted finger targets.
            * - ``max_delta_per_step``
              - Maximum normalized finger movement allowed in one environment step.
            * - ``release_behavior``
              - ``hold`` keeps the last glove target when idle; ``policy`` returns finger control to the policy on release.
            * - ``intervention_mode``
              - ``relative`` adds glove deltas to the current measured hand state on takeover; ``absolute`` tracks glove targets directly.

         **Camera naming and crop regions**

         Enabled cameras follow ``camera_serials`` order (``wrist_1``, ``wrist_2``, ...) unless mapped in ``override_cfg.camera_names``. To name and crop cameras by serial number:

         .. code-block:: yaml

            camera_names:
              "SERIAL1": wrist_1
              "SERIAL2": global
            camera_crop_regions:
              "SERIAL1": [0.2, 0.1, 0.9, 0.8]

         Keep ``main_image_key`` and ``reward.model.camera_keys`` aligned with the active names in ``camera_names``.

Results and Troubleshooting
---------------------------

Monitor ``env/success_once``, reward-model probabilities, and SAC losses in TensorBoard (``tensorboard --logdir ./logs``); see :doc:`Training metrics <../../reference/metrics>` for logging options.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Symptom
     - Fix
   * - Permission denied opening ``/dev/ttyUSB0`` or ``/dev/ttyACM0``
     - Add your user to the ``dialout`` group (``sudo usermod -aG dialout "$USER"``) and re-login, then check the serial paths in ``end_effector_config`` and ``glove_config.pipeline_config``.
   * - Hand fingers do not follow the data glove
     - Engage the SpaceMouse left button (hold or toggle per ``left_button_mode``) and verify that ``glove_config.pipeline_config`` matches the glove type, hand side, and serial port.
   * - Startup reports that ``RLinf-dexterous-hands>=0.2.0`` is required, or fails on ``command_interval_s`` or ``require_feedback``
     - Run ``pip install -U "RLinf-dexterous-hands[glove]>=0.2.0"`` on the control node, and check serial wiring and motor IDs if measured feedback is reported stale or missing.
   * - Reward model rejects checkpoint or reads the wrong camera view
     - Confirm ``reward.model.camera_keys`` matches the camera names and order recorded during reward training, and that every named camera is enabled in ``camera_serials``.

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

      Install the ``franka`` environment on both the Franka control node and the GPU training node, then upgrade the external hand and glove drivers to ``RLinf-dexterous-hands[glove]>=0.2.0``:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env franka && source .venv/bin/activate
         uv pip install "RLinf-dexterous-hands[glove]>=0.2.0"

      **2. Verify hardware and configure teleoperation**

      Put the Franka arm into programming mode, move it to the task target pose, unlock FCI in Franka Desk, and run the controller check (enter ``getpos_euler`` at the prompt):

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
               pipeline_config: builtin:psiglove_2_ruiyan_left
               release_behavior: policy
               intervention_mode: relative

      ``builtin:psiglove_2_ruiyan_left`` is the bundled PSI glove (22-channel) to left Ruiyan hand pipeline. It opens ``/dev/ttyACM0`` and uses reference calibration measured on one glove. For another serial port or glove, set ``pipeline_config`` to your own YAML file path (or an inline mapping with ``glove``, ``retargeting`` and ``hand`` sections) and recalibrate ``retargeting.mapping_file``; a ``psiglove_2`` glove cannot use ``channel_linear`` without a ``mapping_file``.

      During teleoperation, the SpaceMouse puck drives 6-D arm motion and the data glove drives 6-D finger articulation:

      - **Left button**: gates hand intervention. With ``left_button_mode: hold`` (default), holding the button engages glove control; with ``left_button_mode: toggle``, each click latches intervention on or off.
      - **Right button**: labels positive frames during reward collection when ``right_button_labels_only: true``, or terminates the current episode as a manual failure when ``right_button_ends_episode: true``.

      **3. Collect data and launch online RLPD**

      Follow :doc:`dexhand_collection` to collect multi-view reward frames, review the dataset, train the multi-view ResNet reward model, and collect expert demonstrations.

      ``realworld_dexpnp_rlpd_cnn_async.yaml`` uses **2 nodes** (``cluster.num_nodes: 2``: GPU training node as rank 0, Franka control node as rank 1). Set your robot IP, serial ports, camera serials, demo buffer path, and trained multi-view reward checkpoint (``reward.model.camera_keys`` must match reward training), start the two-node Ray cluster per :doc:`franka`, and launch training on the GPU head node:

      .. code-block:: bash

         bash examples/embodiment/run_realworld_async.sh realworld_dexpnp_rlpd_cnn_async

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

         **Glove intervention behavior**

         .. list-table::
            :header-rows: 1
            :widths: 30 70

            * - Key
              - Effect
            * - ``glove_config.release_behavior``
              - ``hold`` keeps the last glove target when idle; ``policy`` returns finger control to the policy on release.
            * - ``glove_config.intervention_mode``
              - ``relative`` adds glove deltas to the current measured hand state on takeover; ``absolute`` tracks glove targets directly.

         **Camera naming and crop regions**

         Name and crop cameras by serial number:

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
     - Engage the SpaceMouse left button (hold or toggle per ``left_button_mode``) and verify that ``glove_config.pipeline_config`` matches the glove type, hand side, and serial port. If measured feedback is reported missing or stale, check the hand serial wiring and motor IDs.
   * - Startup reports that ``RLinf-dexterous-hands>=0.2.0`` is required
     - Run ``uv pip install "RLinf-dexterous-hands[glove]>=0.2.0"`` on the control node.
   * - Reward model rejects checkpoint or reads the wrong camera view
     - Confirm ``reward.model.camera_keys`` matches the camera names and order recorded during reward training, and that every named camera is enabled in ``camera_serials``.

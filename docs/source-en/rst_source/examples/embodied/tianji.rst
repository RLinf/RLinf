Tianji Marvin M6 Setup
======================

Connect a Tianji Marvin M6 dual-arm robot to RLinf over ROS 2, check that both arms report joint state, and configure ``TianjiReachEnv-v1`` for real-world rollouts.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      Joint-position policies

   .. grid-item-card:: Algorithms
      :text-align: center

      Env only (custom config)

   .. grid-item-card:: Tasks
      :text-align: center

      Dual-arm joint reach

   .. grid-item-card:: Hardware
      :text-align: center

      Marvin M6 · ROS 2 driver · cameras

| **You'll do:** install → start the ROS 2 driver → run the hardware check → configure the reach env.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · a ROS 2 driver for the Marvin (see step 2 below).

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Task
     - Config / Entry Point
     - Description
   * - Hardware check
     - ``check_robot_parts Tianji``
     - Connect both arms, read joint state, and disconnect, without moving the robot.
   * - Joint reach
     - ``TianjiReachEnv-v1``
     - Reach and hold a 14-joint target with both arms; checks the control link end to end.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Field
     - Description
   * - Observation
     - 14 joint positions in radians, left arm then right, in URDF order (``Joint1_L`` to ``Joint7_R``), plus one ``128 x 128`` RGB image per configured camera.
   * - Action
     - 14 absolute joint targets in radians, left arm then right, bounded by the Marvin URDF joint limits. There is no gripper.
   * - Reward
     - ``1.0`` when every joint is within ``reward_threshold`` (``0.05`` rad) of the target, or the negative joint distance with ``use_dense_reward: true``. Success ends the episode in both modes.
   * - Prompt
     - ``reach a dual-arm joint configuration``

Joint names, order, and units match the Marvin M6 URDF, so a policy trained in a simulator that loads the same URDF sees the same numbers on the robot.

Hardware and Safety
-------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Component
     - Requirement
   * - Robot
     - Tianji Marvin M6 with two 7-DoF arms.
   * - ROS 2 driver
     - Publishes both arms' joint states and runs one joint trajectory controller per arm.
   * - Controller PC
     - Linux host on the driver's ROS 2 network, with ROS 2 installed. The controller PC needs no GPU.
   * - Cameras
     - Wrist cameras per arm and head cameras on the mast (``realsense``, ``zed``, or ``lumos``). A rollout needs at least the camera that ``main_image_key`` names; the hardware check needs none.
   * - Training node (optional)
     - Linux GPU server on the same network for multi-node rollout and training.

.. warning::

   Keep the emergency stop within reach. Creating ``TianjiReachEnv-v1`` moves **both arms at once** to ``reset_joint_qpos`` (all zeros by default) at up to 30 deg/s. Every episode reset, including the first one a rollout runs, makes the same move. Clear the space around both arms and set ``reset_joint_qpos`` to a pose you have checked. ``reset_on_init: false`` only skips the move at construction.

The URDF limits stop each joint at the end of its travel, but they do not keep one arm from hitting the other arm, the stand, or a camera mount. Narrow ``joint_limit_low`` and ``joint_limit_high`` to a range you have checked is clear. The env refuses reset and target poses outside those bounds.

RLinf stops sending motion when the driver stops publishing joint states for more than 1 s.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: Robot Controller Node

      **1. Install**

      ``rclpy`` loads compiled extensions from the host ROS 2 installation, so the virtualenv must use the same Python version as ``/usr/bin/python3``:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         ROS_PY=$(/usr/bin/python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
         rlinf install --no-flash-attn embodied --env dummy --python "$ROS_PY"

      The ``dummy`` env installs no camera SDK, so install the RealSense SDK, which the default camera type uses. Source ROS 2 and the virtualenv, install the SDK, then confirm that everything imports. Replace ``<distro>`` with your ROS 2 release, such as ``humble`` or ``jazzy``:

      .. code-block:: bash

         source /opt/ros/<distro>/setup.bash
         source .venv/bin/activate
         uv pip install pyrealsense2
         python -c "import rclpy, control_msgs.action, trajectory_msgs.msg, pyrealsense2"

      Source the same two scripts before ``ray start`` on this node, so Ray workers inherit ROS 2.

      **2. Start the ROS 2 driver**

      Start the Marvin's ROS 2 driver, then list what it exposes:

      .. code-block:: bash

         ros2 action list | grep follow_joint_trajectory
         ros2 topic echo /joint_states --once

      RLinf expects these names by default:

      .. list-table::
         :header-rows: 1
         :widths: 30 35 35

         * - Interface
           - Left arm
           - Right arm
         * - Trajectory action
           - ``/left_arm_controller/follow_joint_trajectory``
           - ``/right_arm_controller/follow_joint_trajectory``
         * - Joint states topic
           - ``/joint_states``
           - ``/joint_states``
         * - Joint names
           - ``Joint1_L`` ... ``Joint7_L``
           - ``Joint1_R`` ... ``Joint7_R``

      The driver may publish both arms on one topic or on two, in any order. If your driver uses other names, set them per arm under ``arm_settings`` in the hardware config:

      .. code-block:: yaml

         hardware:
           type: Tianji
           configs:
             - node_rank: 0
               robot_ip: 192.168.1.190
               arm_settings:
                 left:
                   trajectory_action: /left_arm_controller/follow_joint_trajectory
                   joint_states_topic: /joint_states
                 right:
                   trajectory_action: /right_arm_controller/follow_joint_trajectory
               head_camera_serials: [<serial>]

      RLinf reaches the arms over ROS 2 and only records ``robot_ip``. ``<serial>`` is the camera's serial number. Add ``left_camera_serials`` and ``right_camera_serials`` for wrist cameras.

      **3. Check the Hardware**

      Check that both arms connect, report joint state, and disconnect cleanly. This command never moves the arms:

      .. code-block:: bash

         python -m toolkits.realworld_check.check_robot_parts Tianji \
           --arg robot_ip=192.168.1.190 --arg node_rank=0

      It prints each arm's joint positions and velocities, then confirms that nothing is still connected. Add ``--mock`` to run the same check without hardware.

      **4. Configure the Reach Env**

      Use ``examples/embodiment/config/env/tianji_reach.yaml`` as your experiment's env config. Put the hardware block from step 2 under ``cluster.node_groups[].hardware``. In the env's ``override_cfg``, set ``reset_joint_qpos`` and ``target_joint_qpos`` to 14 joint values each, left arm first. For a robot node and a GPU node, see :doc:`Two-Node Robot + GPU Ray Setup <../../guides/realworld_robot>`.

Visualization and Results
-------------------------

Watch ``env/success_once`` in TensorBoard for reach success. :doc:`Training Metrics </rst_source/reference/metrics>` lists the other metrics.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Fix
   * - ``Trajectory action ... is not available``
     - Start the driver first, or set ``trajectory_action`` to a name ``ros2 action list`` shows. Check that both hosts use the same ``ROS_DOMAIN_ID``.
   * - ``No /joint_states carrying [...]``
     - The topic has no joints with that arm's expected names. Under ``arm_settings``, set the arm's joint names or topic to match ``ros2 topic echo``.
   * - ``refusing to command motion``
     - The driver stopped publishing joint states. Check the driver and the network, then reconnect.
   * - ``was rejected`` or ``finished unsuccessfully``
     - The controller refused or aborted the goal, for example during a protective stop. Clear the fault on the robot, then reconnect.
   * - ``import rclpy`` fails
     - Recreate ``.venv`` with ``--python "$ROS_PY"``, and source ROS 2 before activating ``.venv``.

New Real-World Tasks
--------------------

To build a manipulation task on the same arms, follow :doc:`New Real-World Tasks </rst_source/extending/new_task>`.

Go2 High-Level Control
======================

The Gymnasium task ``Go2DriveEnv-v1`` connects to the robot on the first ``reset()`` and reads joint and IMU data from ``rt/lowstate``. For a direction check, RLinf sends a body velocity command through Unitree's ``SportClient``. The Go2's onboard controller handles gait and joint control.

Set ``max_num_steps`` to the number of velocity commands per episode. The drive task requests a stop at that limit. Leave keyboard episode control disabled when driving hardware.

Overview
--------

.. grid:: 2 4 4 4

   .. grid-item-card:: Models

      Manual velocity commands.

   .. grid-item-card:: Algorithms

      No training recipe.

   .. grid-item-card:: Tasks

      State reception and six directions.

   .. grid-item-card:: Hardware

      Go2 EDU and a Linux controller.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Check
     - Requested action
   * - Read-only
     - State samples without motion commands.
   * - ``forward`` / ``backward``
     - Move forward or backward at 0.3 m/s.
   * - ``left`` / ``right``
     - Move sideways at 0.3 m/s.
   * - ``turn_left`` / ``turn_right``
     - Turn left or right at 0.5 rad/s.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Field
     - Contract
   * - Observation
     - Orientation, angular velocity, twelve joint positions and velocities, battery voltage, and four raw foot-force readings.
   * - Action
     - Forward speed, leftward speed, and left turn rate, in that order. The respective limits are ±0.3 m/s, ±0.3 m/s, and ±0.5 rad/s.
   * - Reward
     - Zero. This check does not train a policy.

Setup and Run
-------------

**Prerequisites:** Follow the :doc:`installation guide </rst_source/start/installation>` to prepare the Linux controller. Use a dedicated network interface connected to the Go2 EDU.

.. tab-set::

   .. tab-item:: Go2 EDU

      **1. Install the SDK**

      On the Linux controller, follow the `Unitree SDK instructions <https://github.com/unitreerobotics/unitree_sdk2_python/tree/814556d15970dd2ecf1c9984e845ca02ab07e206>`_ to install native CycloneDDS 0.10.x and export ``CYCLONEDDS_HOME`` in your shell. The Python 3.11 bindings build against this library. From the RLinf repository root, install the SDK in the same shell:

      .. code-block:: bash

         bash requirements/install.sh embodied --env go2_sport
         source .venv/bin/activate

      Configure the network interface as described in the SDK instructions. The controller computer needs no GPU or policy weights.

      **2. Check state and motion**

      Replace ``<interface>`` with the network interface attached to the Go2. Preview a command without opening SDK channels:

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_sport --interface <interface> --direction forward --dry-run

      The plan reports ``hardware_access: false``. Check state reception separately:

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_sport --interface <interface> --readonly

      Open the report under ``outputs/go2_sport/``. Before testing motion, confirm that ``errors`` is empty and all ten steps have ``observation_valid`` set to true. To inspect a single checksum-verified joint and IMU sample from ``rt/lowstate``, run the read-only subscriber in a fresh process.

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_lowstate --interface <interface>

      For motion, keep the original controller active, verify standing posture and clear space, and have the remote ready on site. Close other motion programs before running one direction:

      .. warning::

         A stop request or a low SDK velocity estimate does not establish physical rest. Observe the robot directly and use the remote if motion continues. Network loss or process failure can defeat software stop requests.

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_sport --interface <interface> --direction forward

      Choose one of the six direction names above and enter ``GO`` after the on-site checks. The check sends the command at 10 Hz for one second, then requests a stop. Use ``--seconds 2`` for two seconds or ``--output <path>`` to choose a new report file.

      .. warning::

         A stop request or a low SDK velocity estimate does not establish physical rest. Observe the robot directly and use the remote if motion continues. Network loss or process failure can defeat software stop requests.

Record Handset Demonstrations
-----------------------------

Use the standard collection command after checking state reception. Verify on site that the original handset still sends stick readings with native stick driving isolated. Check the stick directions and test an independent stop. Center both sticks before starting each episode.

.. code-block:: bash

   bash examples/embodiment/collect_data.sh collect_data_go2 \
     cluster.node_groups.0.hardware.configs.0.interface='<interface>' \
     cluster.node_groups.0.hardware.configs.0.enable_motion=true \
     env.eval.override_cfg.handset_control_confirmed=true

Replace ``<interface>`` with the robot network interface. The collection configuration leaves motion disabled until you opt in. The default run records one two-second episode at 10 Hz.

On the tested Go2, the independent handset topic can fall silent when the sticks are centered. A fresh, checksum-verified ``rt/lf/lowstate`` remote packet with header ``55 51`` allows a zero action in this case. A deflection requires a fresh ``rt/wirelesscontroller`` sample. When the two samples disagree on a drive-axis direction after applying the dead zone, RLinf issues a zero action and records ``go2_handset_direction_conflict``. It resumes nonzero commands once the directions agree. The collector stops and closes the robot if the remote packet is invalid, the required input or SDK speed feedback expires, or it receives a handset button press. Confirm the remote packet behavior on your firmware before enabling motion.

Each pickle in the run's collected data directory holds 20 executed velocity commands and 21 observations. The state vector contains battery voltage, foot force, angular velocity, joint positions, joint velocities, and orientation, in that order. Each step's info holds the selected stick axes (from lowstate at center or the handset topic during deflection) and estimated speed, with host reception times. A completed time-limited episode counts toward the collection target without a task success label.

Visualization and Results
-------------------------

A successful motion check requires ``sdk_stop_estimate`` to be ``below_thresholds``. Record your observation of the motion and stop separately. Measure travel distance, turn angle, and stopping distance separately if your application requires them.

If the Gym environment reports a motion fault that requires reconnection, confirm the robot has stopped, close the environment, then create a new one and call ``reset()``.

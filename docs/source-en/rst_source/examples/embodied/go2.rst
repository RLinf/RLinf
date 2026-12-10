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

Posture Commands
----------------

Use ``check_go2_posture`` to request one posture change. Keep the robot stable, clear the surrounding area, and have a tested remote stop ready. The command uses the configured network interface and asks for ``GO`` before accessing hardware.

.. list-table::
   :header-rows: 1

   * - ``--posture``
     - SDK request
   * - ``stand_up``
     - ``StandUp()``
   * - ``stand_down``
     - ``StandDown()``
   * - ``balance_stand``
     - ``BalanceStand()``

.. code-block:: bash

   python -m toolkits.realworld_check.check_go2_posture --interface <interface> --posture stand_up --dry-run
   python -m toolkits.realworld_check.check_go2_posture --interface <interface> --posture stand_up

Replace ``<interface>`` with the robot network interface and choose a posture from the table. The tool requests a stop before sending the selected SDK request once, checks state reception for three seconds, then closes the connection. Reports are saved under ``outputs/go2_posture``; use ``--output <path>`` to select a new file. ``sdk_acknowledged`` records a successful SDK response. Confirm the resulting posture on site.

If state reception expires or an SDK request fails, check the robot's condition before starting another check with a new connection. Velocity collection continues to use ``[vx, vy, yaw_rate]``.

Physics Verification
--------------------

Use MuJoCo 3.3.7 with the `Menagerie Go2 model <https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2>`_ to check the posture adapter offline. Install ``mujoco==3.3.7``, ``imageio-ffmpeg`` and ``opencv-python-headless`` in the RLinf environment, then run with the model's scene file.

.. code-block:: bash

   MUJOCO_GL=egl PYTHONPATH=.:tests python -m toolkits.realworld_check.check_go2_posture_sim \
     --scene <model-directory>/unitree_go2/scene.xml --output outputs/go2_posture_physics

The simulation exercises the production posture adapter through an in-memory SDK transport. A torque-limited PD controller drives the Go2 joints under gravity and contact dynamics. The sequence covers standing up, holding balance during a 15 N lateral push for 0.15 seconds, and lying down. The output directory contains a video, three snapshots, a state trace and a report with acceptance thresholds. This checks the simulated controller and adapter; Unitree firmware behavior requires hardware validation.

Visualization and Results
-------------------------

A successful motion check requires ``sdk_stop_estimate`` to be ``below_thresholds``. Record your observation of the motion and stop separately. Measure travel distance, turn angle, and stopping distance separately if your application requires them.

If the Gym environment reports a motion fault that requires reconnection, confirm the robot has stopped, close the environment, then create a new one and call ``reset()``.

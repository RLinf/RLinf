RL with mjlab (Microduck)
=========================

Train a 50 Hz MLP policy with PPO on `Microduck <https://github.com/pollen-robotics/microduck_rl>`__ bipedal locomotion and trick tasks in `mjlab <https://github.com/mujocolab/mjlab>`__ (MuJoCo Warp). Simulation uses voltage-controlled Dynamixel XL330 actuator physics through `BAM <https://github.com/Rhoban/bam>`__.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      MLP

   .. grid-item-card:: Algorithms
      :text-align: center

      PPO

   .. grid-item-card:: Tasks
      :text-align: center

      Velocity · VelStand · StandUp · SitStand · GroundPick · BallKick · Roulade · Rollers

   .. grid-item-card:: Hardware
      :text-align: center

      1 node · 1 NVIDIA GPU

| **You'll do:** install → select a task → launch training → watch ``eval/return``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · a CUDA-capable NVIDIA GPU for MuJoCo Warp.

Tasks
~~~~~

Select a task with ``env.train.task_id`` and ``env.eval.task_id``. Velocity, VelStand, StandUp, SitStand, GroundPick, BallKick, and Rollers also provide gear-play variants by inserting ``-Backlash`` before ``MicroDuck`` (for example, ``Mjlab-Velocity-Flat-Backlash-MicroDuck``).

.. list-table::
   :header-rows: 1
   :widths: 46 16 38

   * - Task ID
     - Terrain
     - Focus
   * - ``Mjlab-Velocity-{Flat,Rough}-MicroDuck``
     - Flat / Rough
     - Velocity and head-pose tracking
   * - ``Mjlab-VelStand-{Flat,Rough}-MicroDuck``
     - Flat / Rough
     - Walking and fall recovery in one policy
   * - ``Mjlab-StandUp-{Flat,Rough}-MicroDuck``
     - Flat / Rough
     - Stand up from the ground and hold pose
   * - ``Mjlab-SitStand-{Flat,Rough}-MicroDuck``
     - Flat / Rough
     - Commanded sit and stand transitions
   * - ``Mjlab-GroundPick-{Flat,Rough}-MicroDuck``
     - Flat / Rough
     - Crouch to touch the ground and return to stand
   * - ``Mjlab-BallKick-Flat-MicroDuck``
     - Flat
     - Kick a 70 mm ball forward
   * - ``Mjlab-Roulade-Flat-MicroDuck``
     - Flat
     - Forward roll and land back on the feet
   * - ``Mjlab-Velocity-Flat-MicroDuck-Rollers``
     - Flat
     - Roller-skating velocity tracking on passive wheels

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

All Microduck policies share the same 61-dimensional actor observation and 14-dimensional action space so exported ONNX policies can be hot-swapped on the real robot.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Specification
   * - Observation
     - Actor (61D): body angular velocity (3), projected gravity (3), relative joint positions (14), joint velocities (14), previous action (14), and commands ``[twist(3), head_pose(4), body_pose(6)]``. Critic (76D): clean actor terms without noise or bias plus base linear velocity (3), foot height (2), foot air time (2), foot contact (2), and foot contact forces (6).
   * - Action
     - 14 continuous joint position targets (5 left leg, 4 neck/head, 5 right leg) executed at 50 Hz through the BAM XL330 actuator model.
   * - Reward
     - Task-specific dense reward and regularization terms computed by ``mjlab``.
   * - Prompt
     - None.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: MLP

      **1. Install**

      Install the ``mjlab`` environment into a Python 3.12 virtual environment and activate it:

      .. code-block:: bash

         bash requirements/install.sh --no-flash-attn embodied --env mjlab
         source .venv/bin/activate

      .. note::

         The installer clones ``pollen-robotics/microduck_rl`` into the virtual environment. Its code is licensed under Apache-2.0, and its 3D robot meshes under CC BY-NC-SA 4.0.

      **2. Launch**

      Launch flat-terrain Microduck walking from the repository root:

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh mjlab_microduck_ppo_mlp

      This loads ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml`` (with environment defaults in ``examples/embodiment/config/env/mjlab_microduck.yaml``) and trains with 4096 parallel environments on one GPU.

      To train another task, update ``task_id`` in ``examples/embodiment/config/env/mjlab_microduck.yaml`` (for example ``Mjlab-Velocity-Rough-Backlash-MicroDuck``) and re-run ``run_embodiment.sh``.

      For a quick check or a GPU with less memory, lower ``env.train.total_num_envs``, ``actor.micro_batch_size``, and ``actor.global_batch_size`` together in ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml``.

      To export a trained checkpoint to ONNX for downstream robot runtimes, see ``toolkits/mjlab/README.md``.

Visualization and Results
-------------------------

``run_embodiment.sh`` writes training logs and checkpoints under ``<train_log_path>`` (``./logs/<timestamp>-mjlab_microduck_ppo_mlp``). Launch TensorBoard from the repository root:

.. code:: bash

   tensorboard --logdir ./logs --port 6006

Track ``eval/return``, ``env/return``, ``env/episode_len``, and the ``Episode_Reward/*`` task terms in TensorBoard. See :doc:`Training metrics <../../reference/metrics>` for shared metric definitions.

During training, periodic evaluation runs every ``runner.val_check_interval`` steps (default ``250``). To record evaluation videos during training, set ``env.eval.video_cfg.save_video: True`` in ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml``. Keep recording disabled during throughput runs.

The curves below show a 5000-step ``Mjlab-Velocity-Flat-MicroDuck`` run on one RTX 4090 with 4096 environments (``env/return`` reaches 124.8 and ``env/episode_len`` reaches 967.7 out of 1000 steps; small dips correspond to curriculum transitions):

.. raw:: html

   <div style="display: flex; justify-content: space-between; gap: 12px;">
     <div style="flex: 1; text-align: center;">
       <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/mjlab_microduck/return_curve.png" alt="Microduck episode return curve" style="width: 100%;"/>
       <p><em>Episode Return (env/return)</em></p>
     </div>
     <div style="flex: 1; text-align: center;">
       <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/mjlab_microduck/episode_len_curve.png" alt="Microduck episode length curve" style="width: 100%;"/>
       <p><em>Episode Length (env/episode_len)</em></p>
     </div>
   </div>

Evaluation
----------

Run standalone evaluation on a saved actor checkpoint with ``evaluations/run_eval.sh`` (see :doc:`Evaluation CLI <../../evaluations/reference/cli>` for full CLI options):

.. code:: bash

   bash evaluations/run_eval.sh mjlab mjlab_microduck_ppo_mlp_eval \
       runner.ckpt_path=<train_log_path>/mjlab_microduck_ppo_mlp/checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt

Standalone evaluation writes outputs under ``./logs/<timestamp>-mjlab_microduck_ppo_mlp_eval`` and saves videos in its ``video/eval`` subdirectory by default. Override ``env.eval.video_cfg.save_video=false`` to skip rendering, ``env.eval.task_id=<task_id>`` to evaluate another Microduck task, or ``env.eval.play_mode=true`` to switch from the training disturbance preset (3--6 s pushes on flat velocity) to the headless stress-test preset (no interactive viewer):

- **Velocity / SitStand / BallKick:** applies random pushes every 0.5--1.0 s to test push recovery.
- **Rough terrain** (``*-Rough-*``): disables the difficulty curriculum so evaluation covers the full terrain range.
- **Walk + fall recovery** (``VelStand``): keeps episodes running after a fall and applies stronger, more frequent topple pushes to test repeated stand-up recovery.

The video below shows a standalone evaluation rollout of the step-5000 checkpoint on ``Mjlab-Velocity-Flat-MicroDuck`` (``play_mode=false``, mean ``eval/return`` 149.8, mean ``eval/episode_len`` 903.8 / 1000 across 16 worlds):

.. raw:: html

   <div style="text-align: center;">
     <video controls autoplay loop muted playsinline preload="metadata" width="640">
       <source src="https://raw.githubusercontent.com/RLinf/misc/main/pic/mjlab_microduck/microduck_walk_eval.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

Custom Hardware Sim2Real Adaptation (Feetech HD-1910 Example)
-------------------------------------------------------------

If your Microduck build differs from the upstream Dynamixel XL330 + Raspberry Pi Zero hardware—for example using **Feetech HD-1910 serial-bus servos + Radxa Cubie A7Z + a rear NP-F550 2S Li-ion battery** (~987 g total)—deploying an XL330 policy directly typically causes COM mismatch, low-frequency limit-cycle oscillations, or asymmetric push recovery.

RLinf includes a self-contained custom hardware task ``Mjlab-Velocity-Flat-MicroDuck-HD1910`` in ``rlinf/envs/sim/mjlab/tasks/microduck_hd1910.py`` together with ``examples/embodiment/config/mjlab_microduck_hd1910_ppo_mlp.yaml``. Launch training from the repository root:

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh mjlab_microduck_hd1910_ppo_mlp

After training, verify closed-loop standing, push recovery, and walking in standalone MuJoCo with ``toolkits/mjlab/verify_hd1910_mujoco.py``, then export to ONNX via ``toolkits/mjlab/export_onnx.py --opset 17``.

Sim2Real Parameter Reference and Tuning Guide
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The tunable Sim2Real parameters in ``rlinf/envs/sim/mjlab/tasks/microduck_hd1910.py`` fall into five groups:

**1. Mass and COM Alignment (``get_hd1910_walk_spec``)**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Value
     - Physical Meaning and Tuning Rule
   * - ``trunk_base.mass`` / ``ipos[0]``
     - ``0.290 kg`` / ``+0.010 m``
     - Trunk + rear battery mass and fore-aft COM offset. **Rule:** align the whole-body simulated COM X directly over the foot geometry center at the home pose (``+13.9 mm`` vs ``+14.5 mm``). If simulated COM sits >10 mm behind the foot center, the policy learns a permanent forward ankle preload at upright and struggles to recover from forward pushes on hardware.
   * - ``jaw_soft`` mass scale / ``ipos[0]``
     - ``×1.45`` / ``+0.033 m``
     - Forward head payload (compute board, heatsink/fan, servo driver board). Scale proportionally if swapping compute modules or adding cameras.
   * - ``_LEG_BODIES`` / ``_HEAD_BODIES``
     - ``×1.20`` / ``×1.25``
     - Mass/inertia ratios for HD-1910 servos, brackets, and printed shells relative to the XL330 XML.
   * - ``randomize_mass_inertia`` / ``randomize_head_com``
     - ``±20%`` / ``±25 mm (X)``
     - Wide mass, inertia, and COM domain randomization (~``±14 mm`` whole-body COM coverage) to absorb assembly tolerances and cable pull.

**2. Standing Zero Pose (``HOME_FRAME_HD1910``)**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Value
     - Physical Meaning and Tuning Rule
   * - ``left/right_hip_roll``
     - ``-5°`` / ``+5°``
     - Keeps both foot soles completely flat on the ground at rest.
   * - ``left/right_knee``
     - ``57.3°`` bend (``±0.0049 rad``)
     - Standard ``<`` bird-leg stance. Avoid excessively deep static crouches (e.g., ``86°``) with narrow ``pose`` stds, which saturate the Gaussian pose reward and cause deep-squat gaits.
   * - ``_TRIM6_RAD`` (hip/ankle shift)
     - ``+6.0°``
     - Shifts both hips ``6°`` more vertical while compensating both ankles ``6°`` equally so the feet stay flat and shift ``~11 mm`` forward (centering COM over the soles). **Must match deployment ``--com-trim`` exactly.**
   * - ``reset_base.z`` / ``nominal_height``
     - ``0.118–0.128 m`` / ``0.117 m``
     - Trunk spawn and target height matching the calibrated zero pose.

**3. Loaded Actuator Dynamics and Delay (``HD1910_ACTUATORS``)**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Value
     - Physical Meaning and Tuning Rule
   * - ``stiffness`` / ``damping``
     - ``2.0`` / ``0.22``
     - Simulated PD stiffness (N·m/rad) and damping (N·m·s/rad). Running a soft-PD policy on stiff factory servo gains (e.g., HD-1910 ``Kp=32`` at 8.0 V, equivalent to ~6.5 N·m/rad) excites a **7 Hz pitch resonance**; match hardware SRAM ``Kp/Kd`` to the simulated time constant (e.g., ``Kp=12..16, Kd=48..60``).
   * - ``effort_limit`` / ``saturation_effort``
     - ``0.60`` / ``0.72 N·m``
     - Matches the hardware torque cap (``Torque_Limit=550``) used to prevent 5 V UBEC brownout resets.
   * - ``velocity_limit``
     - ``6.5 rad/s``
     - Peak loaded servo angular velocity measured from 50 Hz flight traces (``6.2–6.9 rad/s``).
   * - ``delay_min_lag`` / ``delay_max_lag``
     - ``7–13`` substeps (``35–65 ms``)
     - Pure command/bus delay at 5 ms physics dt; combined with first-order actuator lag, this matches the **60–80 ms loaded closed-loop lag** measured on real hips/knees and prevents 2.5 Hz limit-cycle oscillations.
   * - ``randomize_pd_gains`` / ``effort_limits`` / ``joint_friction``
     - ``0.65–1.50×`` / ``0.75–1.25×`` / ``0.5–1.5×``
     - Covers 2S battery voltage sag (8.4 V → 6.8 V) and per-servo gearbox stiction variance.

**4. Action Space and Smoothness Regularization**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Value
     - Physical Meaning and Tuning Rule
   * - ``joint_pos.scale`` / ``clip``
     - ``0.50`` / ``(-1.5, 1.5)``
     - Maps 1 action unit to ``0.50 rad`` with a hard ``±0.75 rad (±43°)`` delta cap, eliminating high-frequency chatter while preserving full stride range. Deployment must match ``--action-scale`` / ``--action-clip`` and feed **raw unscaled** ``last_action`` into ``obs[34:48]``.
   * - ``torque_l2``
     - ``-0.02``
     - Penalizes squared motor torques to prevent opposing-joint jitter and reduce heat/current draw.
   * - ``action_rate_weight`` curriculum
     - ``-0.45 → -1.80``
     - Progressively smooths consecutive policy outputs so deployment requires minimal extra EMA filtering (avoiding added phase lag).

**5. Posture, Still Standing, and Push-Recovery Curriculum**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Value
     - Physical Meaning and Tuning Rule
   * - ``pose`` (``weight=2.0``) & ``leg_pose_l2`` (``-0.45``)
     - ``std`` stand ``0.12–0.20`` / walk ``0.15–0.40``
     - Combines a Gaussian posture reward with a non-saturating quadratic anchor so legs return cleanly to ``HOME_FRAME_HD1910`` without vanishing gradients.
   * - ``head_pose_tracking``
     - ``weight=2.5, std=0.25``
     - Keeps the neck and head steady during walking and push recovery.
   * - ``stand_still`` & ``standing_envs`` curriculum
     - ``-1.20`` / ``25% → 40%``
     - Penalizes leg velocity and planar/yaw drift at zero velocity command so the robot stands still instead of marching in place.
   * - ``push_robot.velocity_range``
     - ``x: ±0.42`` / ``y: ±0.30 m/s``
     - Applies symmetric fore-aft and lateral velocity impulses every 3–6 s during training to cultivate active step recovery.
   * - Actor sensor noise ``Unoise``
     - ``gyro ±0.03`` / ``grav ±0.02`` / ``dq ±0.35``
     - Matches measured LSM6DSV16X IMU noise and 50 Hz finite-difference joint velocity noise.

Acknowledgements
----------------

This example builds on:

- `pollen-robotics/microduck_rl <https://github.com/pollen-robotics/microduck_rl>`__ for the Microduck robot models, task definitions, reward and domain-randomization recipes, and sim2real setup (code under Apache-2.0; 3D robot meshes under CC BY-NC-SA 4.0).
- `mujocolab/mjlab <https://github.com/mujocolab/mjlab>`__ for the MuJoCo Warp RL environment framework.
- `Rhoban/bam <https://github.com/Rhoban/bam>`__ for the BAM Dynamixel XL330 actuator model.

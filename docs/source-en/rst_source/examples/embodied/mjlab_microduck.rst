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

         pip install rlinf-cli
         rlinf install embodied --env mjlab --no-flash-attn && source .venv/bin/activate

      .. note::

         The installer clones ``pollen-robotics/microduck_rl`` into the virtual environment. Its code is licensed under Apache-2.0, and its 3D robot meshes under CC BY-NC-SA 4.0.

      **2. Launch**

      Launch flat-terrain Microduck walking from the repository root:

      .. code-block:: bash

         rlinf train mjlab_microduck_ppo_mlp

      This loads ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml`` (with environment defaults in ``examples/embodiment/config/env/mjlab_microduck.yaml``) and trains with 4096 parallel environments on one GPU.

      To train another task, update ``task_id`` in ``examples/embodiment/config/env/mjlab_microduck.yaml`` (for example ``Mjlab-Velocity-Rough-Backlash-MicroDuck``) and re-run ``rlinf train``.

      For a quick check or a GPU with less memory, lower ``env.train.total_num_envs``, ``actor.micro_batch_size``, and ``actor.global_batch_size`` together in ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml``.

      To export a trained checkpoint to ONNX for downstream robot runtimes, see ``toolkits/mjlab/README.md``.

Visualization and Results
-------------------------

``rlinf train`` writes training logs and checkpoints under ``<train_log_path>`` (``./logs/<timestamp>-mjlab_microduck_ppo_mlp``). Launch TensorBoard from the repository root:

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

Run standalone evaluation on a saved actor checkpoint with ``rlinf eval`` (see :doc:`Evaluation CLI <../../evaluations/reference/cli>` for full CLI options):

.. code:: bash

   rlinf eval mjlab_microduck_ppo_mlp_eval \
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

Custom Hardware Sim2Real (HD-1910)
----------------------------------

For heavier custom Microduck builds that replace the Dynamixel XL330 servos and Raspberry Pi Zero with **Feetech HD-1910 serial-bus servos, a Radxa Cubie A7Z, and a rear 2S Li-ion battery** (~987 g total), RLinf provides the ``Mjlab-Velocity-Flat-MicroDuck-HD1910`` task and the ``examples/embodiment/config/mjlab_microduck_hd1910_ppo_mlp.yaml`` recipe:

.. code-block:: bash

   rlinf train mjlab_microduck_hd1910_ppo_mlp

After training, check closed-loop upright preload, push recovery, and walking in standalone MuJoCo with ``toolkits/mjlab/verify_hd1910_mujoco.py``, render a preview clip with ``toolkits/mjlab/render_hd1910_video.py``, and export to ONNX with ``toolkits/mjlab/export_onnx.py`` (see ``toolkits/mjlab/README.md``).

.. dropdown:: Sim2Real tuning guide for custom servos and payloads

   The HD-1910 recipe adapts five physical dimensions from the upstream XL330 setup. Adjust the corresponding task settings when porting to another servo or chassis weight:

   .. list-table::
      :header-rows: 1
      :widths: 24 22 54

      * - Dimension
        - HD-1910 setting
        - Tuning rule
      * - Mass and COM alignment
        - ~987 g total; simulated COM aligned within 1 mm of foot center; ±20% mass/inertia and ±25 mm trunk/head COM randomization
        - Align the simulated whole-body COM directly over the foot geometry center at the standing pose. If simulated COM sits more than 10 mm behind the foot center, the policy learns a permanent forward ankle preload and struggles to recover from forward pushes on hardware.
      * - Standing zero pose
        - 57.3° bird-leg knee bend, ±5° hip roll for flat soles, +6° hip/ankle trim keeping feet horizontal (trunk height ~118 mm)
        - Keep the real robot's static standing pose identical to the training home pose. Avoid overly deep static crouches with tight posture tolerances, which saturate posture rewards and induce deep-squat gaits.
      * - Loaded actuator PD and delay
        - Stiffness 3.5 N·m/rad, damping 0.22 N·m·s/rad, torque cap 0.72/0.88 N·m, peak speed 6.5 rad/s, 10–25 ms command delay, 0.70–1.30× Kp / 0.70–1.40× Kd randomization
        - Fit stiffness, damping, and delay from loaded real-robot flight traces (60–80 ms closed-loop lag on HD-1910 hips and knees). Running a soft-PD policy on stiff factory servo gains excites a 7 Hz pitch resonance; under-modeling actuator delay causes 2.5 Hz limit-cycle oscillations when raising deployment gain.
      * - Action scale and smoothness
        - 0.50 rad per action unit, hard clip ±1.5 (±43° max delta), squared-torque penalty -0.02, action-rate penalty curriculum -0.45 to -1.80
        - Smaller action scale plus torque and action-rate regularization produce smooth outputs natively so deployment requires minimal extra EMA filtering. Feed unscaled, unclipped previous actions back into the observation history.
      * - Still standing and push recovery
        - Standing-environment curriculum 25% to 40%, zero-command stand-still penalty -1.20, tighter head tracking, symmetric ±0.28 m/s fore-aft and ±0.20 m/s lateral pushes
        - Increase the stand-still penalty if the robot marches in place at zero velocity command, and keep fore-aft push velocity ranges symmetric so the policy learns active catch steps in both directions.

Acknowledgements
----------------

This example builds on:

- `pollen-robotics/microduck_rl <https://github.com/pollen-robotics/microduck_rl>`__ for the Microduck robot models, task definitions, reward and domain-randomization recipes, and sim2real setup (code under Apache-2.0; 3D robot meshes under CC BY-NC-SA 4.0).
- `mujocolab/mjlab <https://github.com/mujocolab/mjlab>`__ for the MuJoCo Warp RL environment framework.
- `Rhoban/bam <https://github.com/Rhoban/bam>`__ for the BAM Dynamixel XL330 actuator model.
- `fanhao375/microduck-replica <https://github.com/fanhao375/microduck-replica>`__ and `fanhao375/microduck-replica-cad <https://github.com/fanhao375/microduck-replica-cad>`__ for the Feetech HD-1910 + Radxa Cubie A7Z hardware BOM, CAD models, assembly manual, and electronics reference behind the HD-1910 Sim2Real build.
- `UnitClaw/microduck-WWrobot <https://github.com/UnitClaw/microduck-WWrobot>`__ and `tianjin66/microduck-step-3d-models-ai-stl <https://github.com/tianjin66/microduck-step-3d-models-ai-stl>`__ for community Microduck parts lists and 3D mechanical references.
- `Radxa Cubie A7Z documentation <https://docs.radxa.com/en/cubie/a7z/hardware-use/hardware-info>`__ and `Waveshare Bus Servo Adapter (A) documentation <https://docs.waveshare.com/Bus_Servo_Adapter_A/Product-Wiring-Example>`__ for board pinout and TTL servo bus wiring references.

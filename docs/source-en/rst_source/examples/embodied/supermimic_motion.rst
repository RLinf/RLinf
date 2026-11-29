G1 Motion Data Preparation
==========================

Prepare reference motion clips for the :doc:`G1 Motion Tracking Environment <g1_mimic>` and :doc:`SuperMimic <supermimic>`, including offline LAFAN1 conversion, the experimental BONES-SEED path, and custom ``clip_*.pt`` files.

**Prerequisites:** :doc:`Installation </rst_source/start/installation>` · the ``.venv-supermimic`` environment from :doc:`supermimic`.

Setup and Run
-------------

Activate ``.venv-supermimic`` and run all commands from the RLinf repository root.

.. tab-set::

   .. tab-item:: Offline LAFAN1 Conversion

      If the training machine cannot reach Hugging Face, convert LAFAN1 on an internet-connected machine that has an RLinf checkout and Python with ``torch``, ``numpy``, and ``omegaconf``. Because conversion checks against mjlab's G1 default joint pose, export that pose from the training machine first:

      **1. Export the default joint pose on the training machine**

      .. code-block:: bash

         python toolkits/supermimic/prepare_lafan1.py --export-q0 ./g1_q0.pt

      **2. Copy ``g1_q0.pt`` and convert the 40 clips on the internet-connected machine**

      .. code-block:: bash

         python toolkits/supermimic/prepare_lafan1.py --out ./data/lafan1_g1 \
             --q0-file ./g1_q0.pt --accept-license

      **3. Copy ``./data/lafan1_g1`` (including ``manifest.json``) back to the training machine**

      Point ``SUPERMIMIC_MOTION_PATH`` to ``./data/lafan1_g1`` and launch training as shown in :doc:`supermimic`.

   .. tab-item:: Custom Clips

      Save each custom clip in the ``clip_*.pt`` format below inside one folder (loaded in file-name order), point ``SUPERMIMIC_MOTION_PATH`` to it, and pass ``env.train.num_clips=null`` (or ``env.eval.num_clips=null`` for evaluation) to load every clip:

      .. code-block:: bash

         export MUJOCO_GL=disabled
         export SUPERMIMIC_MOTION_PATH=./data/my_clips
         bash examples/embodiment/run_embodiment.sh supermimic_lafan1_gencoord \
             env.train.num_clips=null

      To evaluate more than 40 clips, adjust the evaluation capacity settings in :doc:`../../evaluations/guides/supermimic`. If the directory includes a ``manifest.json``, the loader verifies every clip's SHA-256 and rejects unlisted files; without ``manifest.json``, it validates tensor shapes and values only.

   .. tab-item:: BONES-SEED (Experimental)

      The public G1 retargeting is the Hugging Face dataset `bones-studio/seed <https://huggingface.co/datasets/bones-studio/seed>`_. Accept the license on the dataset page, then download ``g1.tar.gz`` and ``LICENSE.md``:

      .. code-block:: bash

         hf download bones-studio/seed g1.tar.gz LICENSE.md --repo-type dataset --local-dir ./data/bones-seed
         tar -xzf ./data/bones-seed/g1.tar.gz -C ./data/bones-seed

      If the dataset asks you to sign in, run ``hf auth login`` first. The CSVs are under ``./data/bones-seed/g1/csv``.

      Conversion resamples the 120 Hz CSVs to 50 Hz ``clip_*.pt`` files and keeps every clip:

      .. code-block:: bash

         python toolkits/supermimic/convert_bones_seed.py \
             --input ./data/bones-seed/g1/csv \
             --output ./data/bones_g1 \
             --jobs 16

      A successful run ends with ``[bones-seed] done: 142220 converted, 0 skipped, 0 failed``.

      On load, RLinf rejects clips whose names match the exclusion terms listed in Appendix E. That leaves 135,798 of 142,220. The paper's name filter keeps 129,667 and does not publish the full term list.

      This command stays on GPU 0 and loads 40 clips that pass the filter:

      .. code-block:: bash

         export MUJOCO_GL=disabled
         export SUPERMIMIC_MOTION_PATH=./data/bones_g1
         bash examples/embodiment/run_embodiment.sh supermimic_lafan1_gencoord \
             env.train.motion_format=bones_seed env.eval.motion_format=bones_seed

      Setting ``num_clips`` to ``null`` on that ``clip_*.pt`` directory loads the whole library into every actor and every training env worker: about 14 GB of motion and 50 GB of body kinematics per worker. Rollout workers do not load the library.

      The 80,000-update run used a packed directory on 4 GPUs in bf16. Pack only the clips that remain after the name filter, one array per field:

      .. list-table::
         :header-rows: 1
         :widths: 46 54

         * - File
           - Contents
         * - ``root_pos_w.npy``, ``root_quat_w.npy``
           - Root position and quaternion, one row per frame
         * - ``root_lin_vel_w.npy``, ``root_ang_vel_w.npy``
           - Root linear and angular velocity in the world frame
         * - ``joint_pos.npy``, ``joint_vel.npy``
           - 29 joint positions and velocities
         * - ``motion_ends.npy``
           - Exclusive end index of each clip
         * - ``joint_names.json``
           - The 29 G1 joint names, in order
         * - ``q0.npy``, ``motion_names.json``
           - Optional default pose and clip names

      Point ``SUPERMIMIC_MOTION_PATH`` at that directory. The loader converts ``root_ang_vel_w`` to the body frame. The first worker writes body kinematics under ``body_kinematics/``; later workers map those files. Each worker still holds its own copy of the motion tensor.

      .. code-block:: bash

         export MUJOCO_GL=disabled
         export SUPERMIMIC_MOTION_PATH=./data/bones_g1_packed
         bash examples/embodiment/run_embodiment.sh supermimic_lafan1_gencoord \
             env.train.motion_format=bones_seed env.eval.motion_format=bones_seed \
             env.train.num_clips=null env.eval.num_clips=null \
             runner.max_epochs=80000

      The command above is still GPU 0. The reported run also places actor, env, and rollout on GPUs 0-3, using the placement override on the :doc:`supermimic` page with ``0-3`` in place of ``0-1``. The log should report ``kept`` as 135798.

      Full-library evaluation has to cover all 135,798 kept clips. ``env.eval.total_num_envs`` times ``env.eval.rollout_epoch`` must be at least that count; 16,384 and 9 do, with the envs split across four GPUs. Set ``max_steps_per_rollout_epoch`` to the longest kept clip in control steps (frame count minus 1). See :doc:`../../evaluations/guides/supermimic` for the evaluation command.

This training run
~~~~~~~~~~~~~~~~~

The name filter keeps 135,798 clips. One GenCoord run on 4 GPUs in bf16 trained the packed library for 80,000 updates, saved the 20,000 and 80,000 checkpoints, and evaluated both on the full library.

.. list-table::
   :header-rows: 1
   :widths: 14 22 18 24 22

   * - Updates
     - ``normalized_return``
     - Falls
     - ``body_pos_err`` (m)
     - ``torso_ori_err``
   * - 80000
     - 0.937
     - 421 (0.310%)
     - 0.021
     - 0.079
   * - 20000
     - 0.927
     - 830 (0.611%)
     - 0.023
     - —

On the 80,000 checkpoint, 0.997 of the 135,798 clips play to the end. A clip lasts 7.34 s on average.

Numbers recorded during training. The per-step tracking reward tops out at 0.1.

.. list-table::
   :header-rows: 1
   :widths: 16 18 20 22 24

   * - Updates
     - Step reward
     - Fall fraction
     - Actor return
     - ``state_loss``
   * - 20000
     - 0.085
     - 0.0028
     - 13.84
     - 0.0091
   * - 40000
     - 0.086
     - 0.0032
     - 13.91
     - 0.0072
   * - 80000
     - 0.087
     - 0.0033
     - 14.04
     - 0.0077

Seconds per update on the same GenCoord setup:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - GPUs
     - s/update
   * - 1
     - 0.920
   * - 2
     - 0.652
   * - 4
     - 0.367

Clip File Format
----------------

Each ``clip_*.pt`` file is a Python dictionary saved with ``torch.save``:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Key
     - Contents
   * - ``fps``
     - ``50`` or ``30``. A 30 Hz clip is resampled to the 50 Hz control grid and its velocities are recomputed by central difference. A 50 Hz clip is loaded as stored, so **its velocity columns must be accurate**. Other rates are rejected.
   * - ``joint_names``
     - List of 29 joint names in the exact mjlab Unitree G1 order (left leg, right leg, waist, left arm, right arm).
   * - ``q0``
     - 29-dim default joint pose in radians, matching mjlab's standing default pose.
   * - ``state``
     - Float tensor of shape ``[T, 71]`` with the column layout below, finite values only, and unit-norm root quaternions.

Column layout of ``state`` (``[T, 71]``):

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Columns
     - Contents
     - Unit
   * - ``0:3``
     - Root (pelvis) position, world frame
     - m
   * - ``3:7``
     - Root orientation quaternion (``wxyz``)
     - --
   * - ``7:36``
     - Joint positions, in ``joint_names`` order
     - rad
   * - ``36:39``
     - Root linear velocity, world frame
     - m/s
   * - ``39:42``
     - Root angular velocity, root body frame
     - rad/s
   * - ``42:71``
     - Joint velocities
     - rad/s

Export ``g1_q0.pt`` once with ``python toolkits/supermimic/prepare_lafan1.py --export-q0 ./g1_q0.pt``, then save each custom clip dictionary with ``torch.save`` (for example ``clip_000.pt``). The loader validates every clip's keys, joint order, ``q0`` match, quaternion norms, and finite values on startup.

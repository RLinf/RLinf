Tianji CCS-680 Dual Arms
========================

RLinf runs the Tianji CCS-680 through the same real-robot framework and collection entry point as dual-arm Franka. Select the ``Tianji`` hardware type in the environment worker's node group. That worker owns one SDK connection for both arms, the DAS grippers and the two wrist cameras. For two-host inference, place this group on the control host and the rollout worker on the GPU host.

**Prerequisites:** A Linux x86-64 control host with Python 3.11, uv and the matched CCS-680 runtime archive. Place the station collision model on this host for physical PICO collection. See :doc:`RLinf installation <../../start/installation>` for the GPU host setup.

Setup and Run
-------------

.. tab-set::

   .. tab-item:: Install on the control host

      Copy the RLinf source tree containing the Tianji driver to the host. Place the private runtime archive supplied for the installation in a sibling directory named ``tianji-runtime/``. It contains the matched control and batch kinematics libraries, robot model, and DAS serial driver. Run these commands at the RLinf repository root. The last command displays the offline observation and action specifications.

      .. code-block:: bash

         uv venv --python 3.11 .venv
         source .venv/bin/activate
         uv pip install -r requirements/embodied/envs/tianji-cpu.txt
         uv pip install --no-deps -e .
         export TIANJI_SDK_ROOT="$PWD/../tianji-runtime/sdk"
         python requirements/embodied/install_tianji_sdk.py install \
           --archive "$PWD/../tianji-runtime/ccs680-sdk-linux-x86_64.tar.gz" \
           --sdk-root "$TIANJI_SDK_ROOT"
         python -m toolkits.realworld_check.test_tianji

      The installer verifies the bundle's hashes and native ABI. To prepare an archive from a working station, run ``python requirements/embodied/install_tianji_sdk.py pack --archive ccs680-sdk-linux-x86_64.tar.gz`` with ``TIANJI_SDK_ROOT`` set on that station. If you use the standard embodied installer on a control host, set both ``TIANJI_SDK_ARCHIVE`` and ``TIANJI_SDK_ROOT`` before running ``bash requirements/install.sh embodied --env tianji``.

      The profile declares the controller IP, both serial ports and V4L2 paths, tool calibration and payload. To use a site profile, copy the packaged file, edit it, and export its absolute path on the control host.

      .. code-block:: bash

         cp rlinf/robotics/parts/tianji/ccs680.yaml ./my-ccs680.yaml
         export TIANJI_PROFILE="$PWD/my-ccs680.yaml"

   .. tab-item:: Install on the GPU host

      From the same RLinf revision, install the OpenPI policy environment through the embodied installer. Use the same Python and Ray versions on both nodes. For an existing cluster, run ``ray --version`` on the head, then install that exact version in the new node's environment. For example, a head running Ray 2.60.1 requires ``uv pip install 'ray[default]==2.60.1'`` on the new node.

      .. code-block:: bash

         bash requirements/install.sh embodied --model openpi --env tianji

   .. tab-item:: Collect offline

      Run the collection entry point with its default dummy device. It records one ten-step hold episode in the run directory under ``logs/``, in the ``pickle_episode/`` subdirectory. The generic environment returns zero reward, so the episode has no success label and its filename ends in ``fail``.

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_tianji_hold

   .. tab-item:: Read feedback and hold

      Close Marvin Platform or any other program controlling the arms. The SDK uses local UDP port 4730 exclusively. The probe reads both physical feedback streams and reports controller states, errors and frame numbers before disconnecting.

      .. code-block:: bash

         python -m toolkits.realworld_check.test_tianji --probe

      Verify the e-stop, joint mapping, model and clearance on site before enabling the station. Both grippers move to their configured startup aperture (0.05 m by default), and the arms enter joint impedance at their measured joints. Press Ctrl+C to release the device.

      .. code-block:: bash

         python -m toolkits.realworld_check.test_tianji --hold \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

      If the previous session left both arms in a stationary hold, run this command at the control host. It checks the controller feedback and asks for ``IDLE`` before releasing support. A station already reporting idle can go straight to collection.

      .. code-block:: bash

         python -m toolkits.realworld_check.test_tianji --prepare-idle \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

Actions and Observations
------------------------

Each ``TianjiTCPEnv-v1`` action contains 14 absolute targets, with the left arm first. Each arm takes world XYZ in metres, roll, pitch and yaw in radians, and an aperture from 0 to 0.150 m. A reset reads the current state. The hold action uses measured TCP poses and the last commanded apertures.

Observations contain 14 measured TCP and aperture values and two 240 × 320 × 3 RGB images. The example steps at 10 Hz and the native arm loop is scheduled at 50 Hz. A policy can send absolute targets with the same environment's ``step(action)``.

PICO Teleoperation
------------------

Tianji uses the same XRoboToolkit publisher and ZeroMQ receiver as Franka. RLinf takes both hand poses and button states from each message to generate the 14-dimensional station action.

.. tab-set::

   .. tab-item:: Connect the headset and try the dummy arms

      Follow :ref:`the Franka PICO setup <pico-software-setup>` to install PC Service and set up the publisher environment on the control host. Connect one headset and enable streaming. In the publisher repository, set ``zmq.ipc_addr`` in ``configs/vr_bridge.yaml`` to ``tcp://127.0.0.1:5557`` to match the Tianji collection profile. With PC Service running, start the publisher in its own terminal.

      .. code-block:: bash

         source XRoboToolkit-Teleop-Sample-Python/.venv/bin/activate
         python -m vr_data_publisher --config configs/vr_bridge.yaml

      In a second terminal, activate the Tianji environment at the RLinf repository root. Inspect 30 frames for both hands and buttons, then drive the dummy arms with the headset.

      .. code-block:: bash

         python -m toolkits.realworld_check.test_pico_data \
           --zmq-addr tcp://127.0.0.1:5557 --max-messages 30
         bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico

   .. tab-item:: Drive and record the physical arms

      Keep the publisher running and close the dummy collector. Set ``TIANJI_FRONT_MODEL`` to the station's collision model if it is outside the default ``../tianji-runtime/models/marvin/`` directory. Verify the e-stop, tool calibration and gripper clearance, clear the return path, and release both Grips. Starting this profile opens the grippers to 100 mm and returns both arms to the collection preset.

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico_real

      The collector writes ``lerobot_dataset/`` in the run directory. By default, each run has its own directory under ``logs/``. Set ``RLINF_LOG_DIR`` to choose an absolute run directory. In a multi-host setup, use a path writable on the control host. To place just the dataset elsewhere, pass ``env.eval.data_collection.save_dir=/absolute/path`` to the collection command.

The collector checks each arm's direction and modeled clearances from the measured joints, then commands at most 8 degrees per second per joint. PICO preview starts after both arms settle within 1 degree of the preset. A rear start or insufficient clearance stops startup. The model covers the arms, fixed grippers, column and base. The operator checks the table and nearby objects. The arms return automatically at startup.

Release both Grip controls and the Y and B buttons first. Each Grip controls its own arm. The first Grip captures the headset heading, which both hands share until both Grips are released. Each hand anchors at its own measured TCP and controller pose. Releasing a Grip holds that arm's measured joints. Translation gain defaults to 1.2.

Tap Y to toggle the left gripper or B to toggle the right. Real PICO collection starts with both gripper targets at 100 mm. The first tap commands 0 mm and the next commands 100 mm. Holding a button counts once. Both buttons work with Grip released. A stream gap over 0.25 seconds clears the anchors. Return the controls to neutral before clutching again.

Move into position during preview. Press X on the left controller to record and press X again to save. The real collector returns to preview after each save. Tap A on the right controller to return both arms to the front preset. On arrival, both grippers receive the 100 mm open target. When the arms settle, press X for the next take, or skip A and start the next take directly. The program exits after saving the twentieth take. Each stored action is the target the native driver accepted. If the headset reboots and its source clock resets, restart the publisher and collector. See the `standalone pose mapping <https://github.com/BAWANGLONGB/teleop/blob/8373d727c99fd5b8a6530e5e716ecd5a7531a1c9/src/xr_marvin_teleop/control/mapping.py>`_ for the controller math.

Evaluate Pi0 across Two Hosts
-----------------------------

Use one GPU host for inference and one Tianji control host for the environment. Check out the same RLinf revision on both hosts. Activate the OpenPI environment on the GPU host and the Tianji environment on the control host.

Start a dedicated Ray cluster. Use the GPU host as rank 0 and the control host as rank 1. Run each command on its respective host.

.. code-block:: bash

   RLINF_NODE_RANK=0 ray start --head --port=6389

.. code-block:: bash

   export RAY_ADDRESS="<gpu-ip>:6389"
   RLINF_NODE_RANK=1 ray start --address="$RAY_ADDRESS"

On the GPU host, point RLinf at the control host's Python and source checkout. Set the model path and normalization statistics from the same fine-tuning run.

.. code-block:: bash

   export RAY_ADDRESS="<gpu-ip>:6389"
   export TIANJI_NUC_PYTHON="<control-host-venv>/bin/python"
   export TIANJI_NUC_REPO="<control-host-rlinf-checkout>"
   export TIANJI_PI0_MODEL_PATH="<model-directory>"
   export TIANJI_PI0_NORM_STATS="<norm-stats-json>"
   bash evaluations/run_eval.sh realworld realworld_tianji_pi0_eval \
     env.eval.max_episode_steps=4 env.eval.max_steps_per_rollout_epoch=4

This evaluation uses dummy observations on the control host and executes one chunk of four 14-value actions. To check the same model against a recorded camera frame, pass an episode Parquet file to the replay tool on the GPU host.

.. code-block:: bash

   python toolkits/realworld_check/replay_tianji_pi0.py "<episode-parquet>" --frame 0

For a physical run, set `TIANJI_SDK_ROOT` and `TIANJI_FRONT_MODEL` on the GPU host to the runtime and station-model paths on the control host. Set `TIANJI_PROFILE` to a controller profile on the control host if required. Check that the collection reference in `realworld_tianji_pi0_eval_real_4step.yaml` matches your checkpoint and fixture. The physical configuration returns to the collection preset, prepares the right wrist view, and waits three seconds before inference. After checking the work area, emergency stop, gripper clearance, and arm mapping, enable the hardware with the configuration overrides shown below.

.. code-block:: bash

   station=cluster.node_groups.1.hardware.configs.0
   bash evaluations/run_eval.sh realworld realworld_tianji_pi0_eval_real_4step \
     "$station.enable_hardware=true" "$station.confirmed_estop=true" \
     "$station.confirmed_joint_mapping=true" "$station.confirmed_robot_model=CCS-680"

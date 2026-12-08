Tianji CCS-680 Dual Arms
========================

Use RLinf on the Linux x86-64 host connected to the controller and both DAS fingers to hold the arms in joint impedance and collect wrist RGB images and measured poses. The example holds the current pose and runs on a CPU without a policy checkpoint.

**Prerequisites:** Linux x86-64, Python 3.11, uv, and the matched private SDK archive. For GPU policy workers, follow :doc:`RLinf installation <../../start/installation>`.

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
         python toolkits/realworld_check/tianji_sdk.py install \
           --archive "$PWD/../tianji-runtime/ccs680-sdk-linux-x86_64.tar.gz" \
           --sdk-root "$TIANJI_SDK_ROOT"
         python toolkits/realworld_check/tianji_sdk.py check --sdk-root "$TIANJI_SDK_ROOT"
         python toolkits/realworld_check/check_tianji.py

      Review the installation profile for the controller IP, left and right serial and V4L2 devices, base transforms, tool offsets, and payload. To use another installation, copy the complete profile and select it with ``--profile`` for the check tool or ``cluster.node_groups.0.hardware.configs.0.profile_path`` for collection.

      .. code-block:: bash

         cp rlinf/robotics/parts/tianji/ccs680.yaml ./my-ccs680.yaml

   .. tab-item:: Collect offline

      Run the collection entry point with its default dummy device. It records one ten-step hold episode under ``results/tianji_hold/pickle_episode/``. The generic environment returns zero reward, so the episode has no success label and its filename ends in ``fail``.

      .. code-block:: bash

         python examples/embodiment/collect_real_data.py --config-name realworld_tianji_hold

   .. tab-item:: Read feedback and hold

      Close Marvin Platform or any other program controlling the arms. The SDK uses local UDP port 4730 exclusively. The probe reads both physical feedback streams and reports controller states, errors and frame numbers before disconnecting.

      .. code-block:: bash

         python toolkits/realworld_check/check_tianji.py --probe

      Verify the e-stop, joint mapping, model and clearance on site before enabling the station. Both grippers move to their configured startup aperture (0.05 m by default), and the arms enter joint impedance at their measured joints. Press Ctrl+C to release the device.

      .. code-block:: bash

         python toolkits/realworld_check/check_tianji.py --hold \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

      To exercise the RLinf environment and data collection, exit the hold process and run the following command. The environment starts at the measured arm poses, retains the current gripper targets, and releases the hardware after ten steps.

      .. code-block:: bash

         python examples/embodiment/collect_real_data.py --config-name realworld_tianji_hold \
           env.eval.override_cfg.is_dummy=false \
           cluster.node_groups.0.hardware.configs.0.enable_hardware=true \
           cluster.node_groups.0.hardware.configs.0.confirmed_estop=true \
           cluster.node_groups.0.hardware.configs.0.confirmed_joint_mapping=true \
           cluster.node_groups.0.hardware.configs.0.confirmed_robot_model=CCS-680

Actions and Observations
------------------------

Each ``TianjiTCPEnv-v1`` action contains 14 absolute targets, with the left arm first. Each arm takes world XYZ in metres, roll, pitch and yaw in radians, and an aperture from 0 to 0.150 m. A reset reads the current state. The hold action uses measured TCP poses and the last commanded apertures.

Observations contain 14 measured TCP and aperture values and two 240 × 320 × 3 RGB images. The info dictionary includes 14 measured joint angles in radians and two commanded apertures in metres. The example steps at 10 Hz and the native arm loop is scheduled at 50 Hz. A policy can send absolute targets with the same environment's ``step(action)``.

PICO Teleoperation
------------------

Run XRoboToolkit PC Service and the RLinf publisher on the Tianji control host. The headset sends OpenXR poses and buttons. RLinf maps both hands from each frame to its 14-dimensional Tianji action. Open two terminals in the RLinf repository and activate the Tianji Python environment in each.

.. tab-set::

   .. tab-item:: Connect the headset and try the dummy arms

      The standalone project uses `PC Service 1.0.0 <https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/tag/v1.0.0>`_ and the `PICO client 1.1.1 <https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/tag/v1.1.1>`_. The headset must be able to reach the control host. In the first terminal, start the installed service and the publisher. If the service is already running, run just the two Python commands.

      .. code-block:: bash

         bash /opt/apps/roboticsservice/runService.sh
         python toolkits/realworld_check/publish_tianji_pico.py --check-sdk
         python toolkits/realworld_check/publish_tianji_pico.py

      Connect the headset client to the control host's reachable IP address and enable Send. Once the publisher receives both hands, use the second terminal to inspect 30 frames and drive the dummy arms with the headset. Preview and recording are available in this mode.

      .. code-block:: bash

         python toolkits/realworld_check/test_pico_data.py \
           --zmq-addr tcp://127.0.0.1:5557 --max-messages 30
         python examples/embodiment/collect_real_data.py \
           --config-name realworld_tianji_collect_data_pico

   .. tab-item:: Drive and record the physical arms

      Leave the publisher running. Exit dummy collection and release the controller from the hold utility, the old robot server or Marvin Platform. Check both arms with the read-only probe described above. On connection, the fingers move to their configured startup apertures.

      .. code-block:: bash

         python examples/embodiment/collect_real_data.py \
           --config-name realworld_tianji_collect_data_pico \
           env.eval.override_cfg.is_dummy=false \
           cluster.node_groups.0.hardware.configs.0.enable_hardware=true \
           cluster.node_groups.0.hardware.configs.0.confirmed_estop=true \
           cluster.node_groups.0.hardware.configs.0.confirmed_joint_mapping=true \
           cluster.node_groups.0.hardware.configs.0.confirmed_robot_model=CCS-680

      For a different USB layout or tool calibration, append ``"cluster.node_groups.0.hardware.configs.0.profile_path=$TIANJI_PROFILE"`` with the same full profile path used for the probe.

The real collection profile starts from the original front teleoperation preset. Run it from the repository root with the station model at ``../tianji-runtime/models/marvin/marvin_dual.mujoco.xml``, or set ``TIANJI_FRONT_MODEL`` to the absolute model path. Clear the return path, release both Grips, and run:

.. code-block:: bash

   bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico_real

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

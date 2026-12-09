Tianji CCS-680 Dual Arms
========================

Use PICO controllers to record demonstrations with the Tianji CCS-680 dual arms, or run a four-step OpenPI π0 evaluation with a separate GPU host.

**Prerequisites:** Linux x86-64, Python 3.11, uv, and the matched private SDK archive. For GPU policy workers, follow :doc:`RLinf installation <../../start/installation>`.

Setup and Run
-------------

.. tab-set::

   .. tab-item:: Install on the control host

      Copy the RLinf source tree containing the Tianji driver to the host. Place the private runtime archive supplied for the installation in a sibling directory named ``tianji-runtime/``. It contains the matched control and batch kinematics libraries, robot model, and DAS serial driver. Run these commands at the RLinf repository root. The last command displays the offline observation and action specifications.

      .. code-block:: bash

         bash requirements/install.sh embodied --env tianji --install-rlinf
         source .venv/bin/activate
         export TIANJI_SDK_ROOT="$PWD/../tianji-runtime/sdk"
         python toolkits/realworld_check/tianji_sdk.py install \
           --archive "$PWD/../tianji-runtime/ccs680-sdk-linux-x86_64.tar.gz" \
           --sdk-root "$TIANJI_SDK_ROOT"
         python toolkits/realworld_check/tianji_sdk.py check --sdk-root "$TIANJI_SDK_ROOT"
         python toolkits/realworld_check/check_tianji.py

      Review the installation profile for the controller IP, left and right serial and V4L2 devices, base transforms, tool offsets, and payload. To use another installation, copy the complete profile and select it with ``--profile`` for the check tool or ``cluster.node_groups.0.hardware.configs.0.profile_path`` for collection.

      .. code-block:: bash

         cp rlinf/robotics/parts/tianji/ccs680.yaml ./my-ccs680.yaml

   .. tab-item:: Read feedback and hold

      Close Marvin Platform or any other program controlling the arms. The SDK uses local UDP port 4730 exclusively. The probe reads both physical feedback streams and reports controller states, errors and frame numbers before disconnecting.

      .. code-block:: bash

         python toolkits/realworld_check/check_tianji.py --probe

      Verify the e-stop, joint mapping, model and clearance on site before enabling the station. Both grippers move to their configured startup aperture (0.05 m by default), and the arms enter joint impedance at their measured joints. Press Ctrl+C to release the device.

      .. code-block:: bash

         python toolkits/realworld_check/check_tianji.py --hold \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

Actions and Observations
------------------------

Each ``TianjiTCPEnv-v1`` action contains 14 absolute targets, with the left arm first. Each arm takes world XYZ in metres, roll, pitch and yaw in radians, and an aperture from 0 to 0.150 m. A reset reads the current state. The hold action uses measured TCP poses and the last commanded apertures.

Observations contain 14 measured TCP and aperture values and two 240 × 320 × 3 RGB images. The info dictionary includes 14 measured joint angles in radians and two commanded apertures in metres. Both configurations step at 30 Hz and the native arm loop is scheduled at 50 Hz. A policy can send absolute targets with the same environment's ``step(action)``.

PICO Teleoperation
------------------

Run XRoboToolkit PC Service and the RLinf publisher on the Tianji control host. The headset sends OpenXR poses and buttons. RLinf maps both hands from each frame to its 14-dimensional Tianji action. Open two terminals in the RLinf repository and activate the Tianji Python environment in each.

.. tab-set::

   .. tab-item:: Connect the headset

      The standalone project uses `PC Service 1.0.0 <https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/tag/v1.0.0>`_ and the `PICO client 1.1.1 <https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/tag/v1.1.1>`_. The headset must be able to reach the control host. In the first terminal, start the installed service and the publisher. If the service is already running, run just the two Python commands.

      .. code-block:: bash

         bash /opt/apps/roboticsservice/runService.sh
         python toolkits/realworld_check/publish_tianji_pico.py --check-sdk
         python toolkits/realworld_check/publish_tianji_pico.py

      Connect the headset client to the control host and enable Send. Once the publisher receives both hands, inspect 30 frames in the second terminal.

      .. code-block:: bash

         python toolkits/realworld_check/test_pico_data.py \
           --zmq-addr tcp://127.0.0.1:5557 --max-messages 30

   .. tab-item:: Drive and record the physical arms

      Leave the publisher running. Release the controller from the hold utility, robot server or Marvin Platform. Use the probe to check both arms. Confirm the E-stop, joint mapping and CCS-680 model before starting collection.

      Run from the repository root with the station model at ``../tianji-runtime/models/marvin/marvin_dual.mujoco.xml``, or export ``TIANJI_FRONT_MODEL`` in the second terminal with the model's absolute path. For a custom controller profile, export ``TIANJI_PROFILE`` in that terminal and use the same file with the probe's ``--profile`` option.

      At startup both arms return to the front preset and both grippers receive a 100 mm opening target. Clear the return path and release both Grips before starting collection.

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico_real

The collector checks each arm's direction and modeled clearances from the measured joints, then commands at most 8 degrees per second per joint. PICO preview starts after both arms settle within 1 degree of the preset. A rear start or insufficient clearance stops startup. The model covers the arms, fixed grippers, column and base. The operator checks the table and nearby objects. The arms return automatically at startup.

Release both Grip controls and the Y and B buttons first. Each Grip controls its own arm. The first Grip captures the headset heading, which both hands share until both Grips are released. Each hand anchors at its own measured TCP and controller pose. Releasing a Grip holds that arm's measured joints. Translation gain defaults to 1.2.

Tap Y to toggle the left gripper or B to toggle the right. Real PICO collection starts with both gripper targets at 100 mm. The first tap commands 0 mm and the next commands 100 mm. Holding a button counts once. Both buttons work with Grip released. A stream gap over 0.25 seconds clears the anchors. Return the controls to neutral before clutching again.

Move into position during preview. Press X on the left controller to record and press X again to save. The real collector returns to preview after each save. Tap A on the right controller to return both arms to the front preset. On arrival, both grippers receive the 100 mm open target. When the arms settle, press X for the next take, or skip A and start the next take directly. The program exits after saving the twentieth take. Each stored action is the target the native driver accepted. If the headset reboots and its source clock resets, restart the publisher and collector. See the `standalone pose mapping <https://github.com/BAWANGLONGB/teleop/blob/8373d727c99fd5b8a6530e5e716ecd5a7531a1c9/src/xr_marvin_teleop/control/mapping.py>`_ for the controller math.

Evaluate Pi0 across Two Hosts
-----------------------------

Use one GPU host for inference and one Tianji control host for the environment. Check out the same RLinf revision on both hosts. Activate the OpenPI environment on the GPU host and the Tianji environment on the control host.

Before starting the cluster, check that both hosts use the same Python major and minor versions and the same Ray version. If the GPU host already runs Ray 2.60.1, match it on the control host with ``uv pip install "ray[default]==2.60.1"``.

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

On the GPU host, export ``TIANJI_SDK_ROOT`` and ``TIANJI_FRONT_MODEL`` to the SDK and station-model paths on the control host. If the station uses a custom profile, export ``TIANJI_PROFILE`` to its path on the control host.

Check that the starting poses in ``realworld_dual_tianji_openpi_pi0_eval.yaml`` match your checkpoint and fixture. The arms return to the collection preset, adjust the right wrist view and hold for three seconds. After checking the work area, E-stop, gripper clearance and arm mapping, run one chunk of four 14-dimensional actions.

.. code-block:: bash

   station=cluster.node_groups.1.hardware.configs.0
   bash evaluations/run_eval.sh realworld realworld_dual_tianji_openpi_pi0_eval \
     "$station.enable_hardware=true" "$station.confirmed_estop=true" \
     "$station.confirmed_joint_mapping=true" "$station.confirmed_robot_model=CCS-680"

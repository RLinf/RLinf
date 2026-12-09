天机 CCS-680 双臂
=================

用 PICO 手柄遥操作天机 CCS-680 双臂并录制示范数据，也可以用独立的 GPU 主机运行四步 OpenPI π0 真机评估。

**前置条件：** Linux x86-64、Python 3.11、uv 和现场配套的私有 SDK 归档。GPU 推理节点的环境配置见 :doc:`RLinf 安装说明 <../../start/installation>`。

安装与运行
----------

.. tab-set::

   .. tab-item:: 安装到控制主机

      将包含天机驱动的 RLinf 源码放在控制主机上。将现场提供的私有运行包放在 RLinf 的同级目录 ``tianji-runtime/`` 中。包内含配套的控制库、批量运动学库、机器人模型和 DAS 串口驱动。从 RLinf 根目录运行以下命令。最后一条命令在离线状态显示动作和观测维度。

      .. code-block:: bash

         bash requirements/install.sh embodied --env tianji --install-rlinf
         source .venv/bin/activate
         export TIANJI_SDK_ROOT="$PWD/../tianji-runtime/sdk"
         python toolkits/realworld_check/tianji_sdk.py install \
           --archive "$PWD/../tianji-runtime/ccs680-sdk-linux-x86_64.tar.gz" \
           --sdk-root "$TIANJI_SDK_ROOT"
         python toolkits/realworld_check/tianji_sdk.py check --sdk-root "$TIANJI_SDK_ROOT"
         python toolkits/realworld_check/check_tianji.py

      更换控制主机后，核对控制器 IP、左右 USB 串口及 V4L2 设备、基座变换、工具偏置与负载。可复制整份配置，检查工具使用 ``--profile 路径``，采集配置使用 ``cluster.node_groups.0.hardware.configs.0.profile_path``。

      .. code-block:: bash

         cp rlinf/robotics/parts/tianji/ccs680.yaml ./my-ccs680.yaml

   .. tab-item:: 真机反馈与保持

      先退出占用控制器的 Marvin Platform 或其他控制程序。本机 SDK 独占 UDP 4730。以下命令读取左右臂的物理反馈、控制状态、错误码和帧号，读完释放连接。

      .. code-block:: bash

         python toolkits/realworld_check/check_tianji.py --probe

      现场确认急停、关节映射、机器人型号和工作区后，启动持位。连接时两夹爪会向配置的启动开度运动，默认均为 0.05 米。两臂在当前关节位置进入阻抗保持。按 Ctrl+C 退出并释放设备。

      .. code-block:: bash

         python toolkits/realworld_check/check_tianji.py --hold \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

动作与观测
----------

``TianjiTCPEnv-v1`` 每步接收 14 个绝对目标值。前七个属于左臂，后七个属于右臂。每侧依次为世界坐标系的 XYZ（米）、滚转、俯仰、偏航（弧度）和夹距（0 至 0.150 米）。调用 ``reset()`` 读取当前状态。生成保持动作时，TCP 使用实测位姿，夹爪沿用已下发的夹距。

观测含 14 维实测 TCP 与夹距，以及两路 240 × 320 × 3 的 RGB 图像。``info`` 另含 14 维实测关节角（弧度）和 2 维夹爪目标（米）。遥操作和推理的环境频率均为 30 Hz，底层双臂控制循环按 50 Hz 调度。后续推理程序可以通过同一环境的 ``step(action)`` 发送目标。

PICO 手柄遥操作
------------------

在天机控制主机上运行 XRoboToolkit PC Service 和 RLinf 发布器。头显向控制主机发送 OpenXR 位姿和按键，RLinf 将同一帧里的左右手动作映射到天机的 14 维目标。准备两个终端，都进入本仓库根目录并激活天机 Python 环境。

.. tab-set::

   .. tab-item:: 连接头显

      参考独立遥操作项目使用的 `PC Service 1.0.0 <https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/tag/v1.0.0>`_ 和 `PICO 客户端 1.1.1 <https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/tag/v1.1.1>`_。头显与控制主机需网络互通。在已安装服务的控制主机上，先在第一个终端启动服务和发布器。如果服务已运行，直接执行两条 Python 命令。

      .. code-block:: bash

         bash /opt/apps/roboticsservice/runService.sh
         python toolkits/realworld_check/publish_tianji_pico.py --check-sdk
         python toolkits/realworld_check/publish_tianji_pico.py

      用头显客户端连接控制主机并打开 Send。发布器收到双手数据后，在第二个终端查看 30 帧。

      .. code-block:: bash

         python toolkits/realworld_check/test_pico_data.py \
           --zmq-addr tcp://127.0.0.1:5557 --max-messages 30

   .. tab-item:: 遥操作和记录真机

      保持发布器运行，退出占用控制柜的持位工具、机器人服务或 Marvin Platform。用前面的 ``--probe`` 命令读取双臂反馈，现场确认急停、关节映射和 CCS-680 型号。

      从仓库根目录启动采集。站点模型默认位于 ``../tianji-runtime/models/marvin/marvin_dual.mujoco.xml``，如需更换模型，在第二个终端用 ``export TIANJI_FRONT_MODEL`` 导出模型的绝对路径。使用自定义控制器配置时，在同一终端用 ``export TIANJI_PROFILE`` 导出文件路径，探测时用 ``--profile`` 指向同一文件。

      启动采集时，双臂会自动回到正面预备位，两个夹爪的目标开度均为 100 mm。清空回位路径、松开两侧握键后，在第二个终端运行采集命令。

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico_real

程序用实测关节角检查两臂朝向和沿途的模型间隙，然后以最高 8 度/秒的关节指令速度回位。两臂在 1 度误差内静止后才进入 PICO 预览。后方起步或间隙不足会使启动中止。模型覆盖双臂、固定夹爪、立柱和底座，现场桌面及物品仍需操作员确认。启动时自动回位一次。

左右侧握键（Grip）各控制同侧机械臂。先松开两侧握键和 Y、B 键。在第一只手握紧时锁定头显的水平朝向；第二只手加入时共享该朝向。每只手从自己握紧时的手柄和实测 TCP 位姿开始，松开后相应臂保持关节位置。双手都松开后，下次握紧重新锁定朝向。平移倍率默认为 1.2。

按左手 Y 切换左爪，按右手 B 切换右爪。真机 PICO 采集启动时两爪的目标开度均为 100 mm，第一次按下以 0 mm 为目标闭合，再按一次以 100 mm 为目标张开。长按只算一次，松开侧握键也能操作夹爪。停流超过 0.25 秒会放弃原锚点，恢复追踪后先松键、回中，再握紧。

默认可在录制前自由摆位。按一次左手 X 开始，再次按 X 保存。真机采集时，每保存一段就回到预览。按右手 A 可以让双臂回到正面预备位。双臂到位后，两爪都会收到 100 mm 的张开目标。等双臂到位后再按 X 开始下一段，也可以跳过 A 直接按 X。第 20 段保存后程序自动退出。每条 ``actions`` 记录天机执行器接受的目标。头显重启导致源时间戳倒退时，重新启动发布器和采集程序。手柄运动对应的公式见 `独立实现的位姿映射 <https://github.com/BAWANGLONGB/teleop/blob/8373d727c99fd5b8a6530e5e716ecd5a7531a1c9/src/xr_marvin_teleop/control/mapping.py>`_。

双机运行 Pi0 评估
-----------------

GPU 主机负责推理，天机控制机负责环境。两台机器检出同一个 RLinf 版本，在 GPU 主机激活 OpenPI 环境，在控制机激活天机环境。

启动集群前，确认两端的 Python 主版本号、次版本号以及 Ray 版本号一致。如果 GPU 主机已使用 Ray 2.60.1，在控制机执行 ``uv pip install "ray[default]==2.60.1"`` 对齐版本。

启动专用的 Ray 集群。GPU 主机的 rank 为 0，控制机的 rank 为 1。下面两条命令分别在对应主机执行。

.. code-block:: bash

   RLINF_NODE_RANK=0 ray start --head --port=6389

.. code-block:: bash

   export RAY_ADDRESS="<gpu-ip>:6389"
   RLINF_NODE_RANK=1 ray start --address="$RAY_ADDRESS"

在 GPU 主机上填写控制机的 Python 与 RLinf 路径，并指定同一次微调得到的模型目录和归一化文件。

.. code-block:: bash

   export RAY_ADDRESS="<gpu-ip>:6389"
   export TIANJI_NUC_PYTHON="<control-host-venv>/bin/python"
   export TIANJI_NUC_REPO="<control-host-rlinf-checkout>"
   export TIANJI_PI0_MODEL_PATH="<model-directory>"
   export TIANJI_PI0_NORM_STATS="<norm-stats-json>"

在 GPU 主机上用 ``export`` 导出 ``TIANJI_SDK_ROOT`` 和 ``TIANJI_FRONT_MODEL``，分别指向控制机上的 SDK 和站点模型。使用自定义控制器配置时，也要导出 ``TIANJI_PROFILE``，指向控制机上的配置文件。

核对 ``realworld_dual_tianji_openpi_pi0_eval.yaml`` 中的双臂起始位姿，确保与训练数据和当前工位一致。双臂先回到采集起姿，调整右腕视角并持位三秒。确认工作区、急停、夹爪间隙和左右臂映射后运行评估。模型推理一次，双臂依次执行 4 个动作，每个动作包含 14 个目标值。

.. code-block:: bash

   station=cluster.node_groups.1.hardware.configs.0
   bash evaluations/run_eval.sh realworld realworld_dual_tianji_openpi_pi0_eval \
     "$station.enable_hardware=true" "$station.confirmed_estop=true" \
     "$station.confirmed_joint_mapping=true" "$station.confirmed_robot_model=CCS-680"

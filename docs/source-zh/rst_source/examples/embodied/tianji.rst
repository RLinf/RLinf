天机 CCS-680 双臂
=================

天机 CCS-680 与双臂 Franka 使用同一套 RLinf 真机框架和采集入口。在环境节点组中选择硬件类型 ``Tianji``。分配到这台控制机的环境进程通过一个 SDK 会话控制双臂，同时管理两只 DAS 夹爪和两路腕部相机。双机推理时，将环境进程放在 NUC，将 rollout 推理进程放在 GPU 主机。

**准备条件**：控制机使用 Linux x86-64、Python 3.11 和 uv，并备好配套的 CCS-680 运行库压缩包。用 PICO 采集真机数据还需要本站点的碰撞模型。GPU 主机环境见 :doc:`RLinf 安装指南 <../../start/installation>`。

安装与运行
----------

.. tab-set::

   .. tab-item:: 安装到控制主机

      将包含天机驱动的 RLinf 源码放在控制主机上。将现场提供的私有运行包放在 RLinf 的同级目录 ``tianji-runtime/`` 中。包内含配套的控制库、批量运动学库、机器人模型和 DAS 串口驱动。从 RLinf 根目录运行以下命令。最后一条命令在离线状态显示动作和观测维度。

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

      安装器会校验文件哈希和原生库的 ABI。如果需要从已经配好的控制机制作用于部署的包，在那台机器设置 ``TIANJI_SDK_ROOT`` 后运行 ``python requirements/embodied/install_tianji_sdk.py pack --archive ccs680-sdk-linux-x86_64.tar.gz``。如果控制机使用通用安装脚本，先设置 ``TIANJI_SDK_ARCHIVE`` 和 ``TIANJI_SDK_ROOT``，再运行 ``bash requirements/install.sh embodied --env tianji`` 即可一并安装私有 SDK。

      配置文件记录了控制柜 IP、左右夹爪的串口和相机路径、工具标定及负载。首次部署时，复制默认配置，核对本站点的参数，并在控制机上导出文件的绝对路径。

      .. code-block:: bash

         cp rlinf/robotics/parts/tianji/ccs680.yaml ./my-ccs680.yaml
         export TIANJI_PROFILE="$PWD/my-ccs680.yaml"

   .. tab-item:: 安装到 GPU 主机

      在 GPU 主机检出与 NUC 相同版本的 RLinf，通过通用安装脚本配置 OpenPI 推理环境。两台主机应使用相同的 Python 和 Ray 版本。加入已有集群时，在头节点运行 ``ray --version`` 查看版本，再在新节点的环境中安装同一版本。例如，头节点运行 Ray 2.60.1 时，在新节点运行 ``uv pip install 'ray[default]==2.60.1'``。

      .. code-block:: bash

         bash requirements/install.sh embodied --model openpi --env tianji

   .. tab-item:: 离线采集

      用模拟设备运行正式采集入口。默认采集一个 10 步的持位 episode，文件写入 ``logs/`` 下本次运行目录的 ``pickle_episode/`` 子目录。通用环境的奖励为零，文件名中的 ``fail`` 表示未标注任务成功。

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_tianji_hold

   .. tab-item:: 真机反馈与保持

      先退出占用控制器的 Marvin Platform 或其他控制程序。本机 SDK 独占 UDP 4730。以下命令读取左右臂的物理反馈、控制状态、错误码和帧号，读完释放连接。

      .. code-block:: bash

         python -m toolkits.realworld_check.test_tianji --probe

      现场确认急停、关节映射、机器人型号和工作区后，启动持位。连接时两夹爪会向配置的启动开度运动，默认均为 0.05 米。两臂在当前关节位置进入阻抗保持。按 Ctrl+C 退出并释放设备。

      .. code-block:: bash

         python -m toolkits.realworld_check.test_tianji --hold \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

      如果上一次会话结束后双臂仍在持位，在控制机终端运行以下命令。工具会核对双臂反馈，请你在现场确认解除支撑的条件并输入 ``IDLE``。双臂已经空闲时可直接开始采集。

      .. code-block:: bash

         python -m toolkits.realworld_check.test_tianji --prepare-idle \
           --confirmed-estop --confirmed-joint-mapping --confirmed-robot-model CCS-680

动作与观测
----------

``TianjiTCPEnv-v1`` 每步接收 14 个绝对目标值。前七个属于左臂，后七个属于右臂。每侧依次为世界坐标系的 XYZ（米）、滚转、俯仰、偏航（弧度）和夹距（0 至 0.150 米）。调用 ``reset()`` 读取当前状态。生成保持动作时，TCP 使用实测位姿，夹爪沿用已下发的夹距。

观测含 14 维实测 TCP 与夹距，以及两路 240 × 320 × 3 的 RGB 图像。示例默认每秒运行 10 步，底层双臂控制循环按 50 Hz 调度。后续推理程序可以通过同一环境的 ``step(action)`` 发送目标。

PICO 手柄遥操作
------------------

天机沿用 Franka 的 XRoboToolkit 发布器和 ZeroMQ 接收器。RLinf 从同一条消息中读取双手位姿和按键，生成天机的 14 维动作。

.. tab-set::

   .. tab-item:: 连接头显并试操

      按 :ref:`Franka 的 PICO 安装步骤 <pico-software-setup>` 在控制机配置 PC Service 和发布器环境。连接一台头显并打开发送。在发布器仓库的 ``configs/vr_bridge.yaml`` 中，将 ``zmq.ipc_addr`` 设为天机采集配置使用的 ``tcp://127.0.0.1:5557``。启动 PC Service 后，在发布器仓库单独开一个终端运行：

      .. code-block:: bash

         source XRoboToolkit-Teleop-Sample-Python/.venv/bin/activate
         python -m vr_data_publisher --config configs/vr_bridge.yaml

      在第二个终端进入 RLinf 仓库并激活天机环境。先查看 30 帧数据，确认左右手位姿和按键都有反馈，再用手柄试操模拟双臂。

      .. code-block:: bash

         python -m toolkits.realworld_check.test_pico_data \
           --zmq-addr tcp://127.0.0.1:5557 --max-messages 30
         bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico

   .. tab-item:: 遥操作和记录真机

      保持发布器运行，退出模拟采集。默认从 ``../tianji-runtime/models/marvin/`` 加载站点碰撞模型。使用其他位置时，将 ``TIANJI_FRONT_MODEL`` 设为模型文件的绝对路径。确认急停、工具标定和夹爪净空，清空回位路径，松开两侧握键。启动这套配置会将夹爪开度设为 100 毫米，并让双臂返回采集预备位。

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_tianji_collect_data_pico_real

      采集器将 LeRobot 数据集写到本次运行目录下的 ``lerobot_dataset/``。如需指定运行目录，将 ``RLINF_LOG_DIR`` 设为绝对路径。双机部署时，控制机需要能写入这个路径。如需单独指定数据集的父目录，在采集命令末尾加上 ``env.eval.data_collection.save_dir=/absolute/path``。

程序用实测关节角检查两臂朝向和沿途的模型间隙，然后以最高 8 度/秒的关节指令速度回位。两臂在 1 度误差内静止后才进入 PICO 预览。后方起步或间隙不足会使启动中止。模型覆盖双臂、固定夹爪、立柱和底座，现场桌面及物品仍需操作员确认。启动时自动回位一次。

左右侧握键（Grip）各控制同侧机械臂。先松开两侧握键和 Y、B 键。在第一只手握紧时锁定头显的水平朝向；第二只手加入时共享该朝向。每只手从自己握紧时的手柄和实测 TCP 位姿开始，松开后相应臂保持关节位置。双手都松开后，下次握紧重新锁定朝向。平移倍率默认为 1.2。

按左手 Y 切换左爪，按右手 B 切换右爪。真机 PICO 采集启动时两爪的目标开度均为 100 mm，第一次按下以 0 mm 为目标闭合，再按一次以 100 mm 为目标张开。长按只算一次，松开侧握键也能操作夹爪。停流超过 0.25 秒会放弃原锚点，恢复追踪后先松键、回中，再握紧。

默认可在录制前自由摆位。按一次左手 X 开始，再次按 X 保存。真机采集时，每保存一段就回到预览。按右手 A 可以让双臂回到正面预备位。双臂到位后，两爪都会收到 100 mm 的张开目标。等双臂到位后再按 X 开始下一段，也可以跳过 A 直接按 X。第 20 段保存后程序自动退出。每条 ``actions`` 记录天机执行器接受的目标。头显重启导致源时间戳倒退时，重新启动发布器和采集程序。手柄运动对应的公式见 `独立实现的位姿映射 <https://github.com/BAWANGLONGB/teleop/blob/8373d727c99fd5b8a6530e5e716ecd5a7531a1c9/src/xr_marvin_teleop/control/mapping.py>`_。

双机运行 Pi0 评估
-----------------

GPU 主机负责推理，天机控制机负责环境。两台机器检出同一个 RLinf 版本，在 GPU 主机激活 OpenPI 环境，在控制机激活天机环境。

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
   bash evaluations/run_eval.sh realworld realworld_tianji_pi0_eval \
     env.eval.max_episode_steps=4 env.eval.max_steps_per_rollout_epoch=4

控制机提供模拟观测，每轮执行一组 4 步、每步 14 个值的动作。如果要检查模型在采集画面上的输出，在 GPU 主机把一条轨迹的 Parquet 文件传给回放工具。

.. code-block:: bash

   python toolkits/realworld_check/replay_tianji_pi0.py "<episode-parquet>" --frame 0

运行真机评估前，在 GPU 主机设置 `TIANJI_SDK_ROOT` 和 `TIANJI_FRONT_MODEL`，填写控制机上的 SDK 和站点模型路径。需要自定义控制器配置时，通过 `TIANJI_PROFILE` 指定控制机上的配置文件。核对 `realworld_tianji_pi0_eval_real_4step.yaml` 的采集起姿与权重和工位一致。真机先回采集位，再调整右腕视角，持位三秒后开始推理。确认工作区、急停、夹爪间隙和左右臂映射后，用以下参数启用硬件。

.. code-block:: bash

   station=cluster.node_groups.1.hardware.configs.0
   bash evaluations/run_eval.sh realworld realworld_tianji_pi0_eval_real_4step \
     "$station.enable_hardware=true" "$station.confirmed_estop=true" \
     "$station.confirmed_joint_mapping=true" "$station.confirmed_robot_model=CCS-680"

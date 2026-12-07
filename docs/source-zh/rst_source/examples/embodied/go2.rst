Go2 高层运动控制
================

首次调用 Gymnasium 环境 ``Go2DriveEnv-v1`` 的 ``reset()`` 时，环境连接 Go2 EDU，从 ``rt/lowstate`` 读取关节和 IMU 数据。检查运动方向时，RLinf 通过宇树 ``SportClient`` 发送机身速度指令，机载控制器负责步态和关节控制。

用 ``max_num_steps`` 设置每回合的速度指令数，达到上限后环境会请求停车。真机行驶时请关闭键盘回合控制。

概览
----

.. grid:: 2 4 4 4

   .. grid-item-card:: 模型

      手动速度指令。

   .. grid-item-card:: 算法

      无训练流程。

   .. grid-item-card:: 任务

      状态接收与六方向检查。

   .. grid-item-card:: 硬件

      Go2 EDU 与 Linux 控制电脑。

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 检查项
     - 请求的动作
   * - 只读
     - 接收状态，不发送运动指令。
   * - ``forward`` / ``backward``
     - 以 0.3 m/s 前进或后退。
   * - ``left`` / ``right``
     - 以 0.3 m/s 向左或向右平移。
   * - ``turn_left`` / ``turn_right``
     - 以 0.5 rad/s 向左或向右转动。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 字段
     - 约定
   * - 观测
     - 姿态、角速度、12 关节位置与速度、电池电压、四个原始足力值。
   * - 动作
     - 依次为前向速度、左向速度和左转角速度，范围分别为 ±0.3 m/s、±0.3 m/s 和 ±0.5 rad/s。
   * - 奖励
     - 固定为零，此检查不训练 policy。

安装与运行
----------

**前置条件：** 按照 :doc:`安装指南 </rst_source/start/installation>` 准备 Linux 控制电脑，并用独立网卡连接 Go2 EDU。

.. tab-set::

   .. tab-item:: Go2 EDU

      **1. 安装 SDK**

      在 Linux 控制电脑上按 `宇树 SDK 安装说明 <https://github.com/unitreerobotics/unitree_sdk2_python/tree/814556d15970dd2ecf1c9984e845ca02ab07e206>`_ 安装 CycloneDDS 0.10.x 原生库，并导出 ``CYCLONEDDS_HOME``。Python 3.11 的绑定需要这个库才能编译。在同一终端进入 RLinf 仓库根目录，安装 SDK：

      .. code-block:: bash

         bash requirements/install.sh embodied --env go2_sport
         source .venv/bin/activate

      按 SDK 说明配置机器人网卡。控制电脑无需 GPU 或 policy 权重。

      **2. 检查状态与运动**

      将 ``<interface>`` 替换为连接 Go2 的网卡名称。先预览指令，此步骤不建立 SDK 通道：

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_sport --interface <interface> --direction forward --dry-run

      预览结果包含 ``hardware_access: false``。随后单独检查状态接收：

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_sport --interface <interface> --readonly

      查看 ``outputs/go2_sport/`` 中的报告。确认 ``errors`` 为空且 10 条记录的 ``observation_valid`` 均为真，再测试运动。如需从 ``rt/lowstate`` 读取一帧通过校验的关节和 IMU 数据，在新进程中启动只读订阅程序。

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_lowstate --interface <interface>

      运动测试须保持原厂控制器启用，现场确认机器人已站立、场地空旷、遥控器可用，并关闭其他运动程序，再运行单个方向：

      .. warning::

         停止请求和 SDK 低速估计均不能证明物理停稳。请直接观察机器人，运动未停止就使用遥控器。网络断开或进程故障可能导致软件无法请求停止。

      .. code-block:: bash

         python -m toolkits.realworld_check.check_go2_sport --interface <interface> --direction forward

      每次选上表中的一个方向，完成现场检查后输入 ``GO``。程序默认以 10 Hz 发送 1 秒速度指令，随后请求停止。用 ``--seconds 2`` 可延长至 2 秒，用 ``--output <path>`` 可指定新的报告文件。

      .. warning::

         停止请求和 SDK 低速估计均不能证明物理停稳。请直接观察机器人，运动未停止就使用遥控器。网络断开或进程故障可能导致软件无法请求停止。

录制手柄示范
------------

通过状态接收检查后，使用 RLinf 的标准采集命令。请先在现场确认原厂摇杆直控已隔离，手柄仍能上报轴值，拨杆方向与预期一致，且独立停止手段有效。每轮开始前将双摇杆回中。

.. code-block:: bash

   bash examples/embodiment/collect_data.sh collect_data_go2 \
     cluster.node_groups.0.hardware.configs.0.interface='<interface>' \
     cluster.node_groups.0.hardware.configs.0.enable_motion=true \
     env.eval.override_cfg.handset_control_confirmed=true

将 ``<interface>`` 换成连接 Go2 的网卡名称。采集配置默认禁用运动，现场确认后再通过命令启用。默认以 10 Hz 录制一个 2 秒回合。在已测试的 Go2 上，摇杆回中时独立手柄话题可能停止更新。此时使用新鲜、通过 CRC 校验且数据头为 ``55 51`` 的 ``rt/lf/lowstate`` 遥控数据允许零速度动作。摇杆偏离中心时仍需新鲜的 ``rt/wirelesscontroller`` 消息。应用摇杆死区后，如果两路数据在任一运动轴上的方向不一致，RLinf 会下发零速度并记录 ``go2_handset_direction_conflict``。方向一致后才恢复非零指令。遥控数据无效、所需输入或 SDK 速度反馈过期、收到手柄按键时，采集器会结束录制并请求停止。开启运动前请确认当前固件的遥控数据行为。

采集目录中的每份 pickle 包含 20 条已下发的速度指令和 21 帧观测。状态向量依次是电池电压、原始足力、角速度、关节位置、关节速度和姿态。每步的附加信息保留用于控制的摇杆轴值（回中时来自低层状态，偏离中心时来自手柄话题）、SDK 估计速度及它们的主机接收时间。完整的定长回合计入采集数量，回合本身没有任务成功标签。

可视化与结果
------------

运动检查通过时，报告中的 ``sdk_stop_estimate`` 为 ``below_thresholds``。请另行记录在现场观察到的运动和停稳情况。如果应用需要行进距离、转角或停止距离，请单独测量。

若 Gym 环境报告运动故障需重新连接，先确认真机已停稳，关闭该环境，再新建环境并调用 ``reset()``。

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

姿态控制
--------

使用 ``check_go2_posture`` 执行一次姿态或阻尼模式切换。运行前确认机器人状态稳定、周围空旷，且遥控器停止操作已经测试有效。程序会在连接硬件前要求输入 ``GO``。

.. list-table::
   :header-rows: 1

   * - ``--posture``
     - 操作
   * - ``stand_up``
     - 起立
   * - ``stand_down``
     - 趴下
   * - ``balance_stand``
     - 平衡站立
   * - ``damp``
     - 阻尼模式
   * - ``recovery_stand``
     - 恢复站立

切换阻尼模式前，按需支撑机器人，避免失去主动支撑后倒下。恢复站立会调用固件的恢复动作，请留足周围空间。将两条命令中的 ``stand_up`` 替换为 ``damp`` 或 ``recovery_stand``，先运行带 ``--dry-run`` 的预览命令，完成现场检查后再运行真机命令。

.. code-block:: bash

   python -m toolkits.realworld_check.check_go2_posture --interface <interface> --posture stand_up --dry-run
   python -m toolkits.realworld_check.check_go2_posture --interface <interface> --posture stand_up

将 ``<interface>`` 替换为连接机器狗的网卡，从表中选择姿态。程序先请求停止移动，再下发一次姿态指令，随后检查 3 秒状态接收并关闭连接。报告保存在 ``outputs/go2_posture``，可用 ``--output <path>`` 指定新文件。``sdk_acknowledged`` 表示 SDK 返回成功，实际姿态仍需现场确认。

状态过期或 SDK 请求失败后，先确认机器狗的实际状态，再通过新连接重新运行检查。恢复站立同样受故障检查约束，不能清除已锁定的通信故障。

物理仿真验证
------------

使用 MuJoCo 3.3.7 和 Menagerie Go2 模型离线验证姿态控制。在 Ubuntu 上安装 Mesa 软件渲染依赖，并在 RLinf 环境中安装 Python 包。Mesa 支持纯 CPU 主机运行这项检查。

.. code-block:: bash

   sudo apt-get install libegl1 libgl1-mesa-dri
   python -m pip install mujoco==3.3.7 imageio-ffmpeg opencv-python-headless
   git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
   git -C mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
   git -C mujoco_menagerie sparse-checkout set unitree_go2

从 RLinf 仓库根目录运行下列命令。场景路径对应刚下载的模型，每次运行请指定一个新的输出目录。

.. code-block:: bash

   MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 PYTHONPATH=.:tests python -m toolkits.realworld_check.check_go2_posture_sim \
     --scene mujoco_menagerie/unitree_go2/scene.xml --output outputs/go2_posture_physics

测试依次执行起立、承受 15 N 且持续 0.15 秒横向推力时的平衡站立、趴下。打开输出目录中的 ``go2-postures.mp4`` 观察动作。程序以状态码 0 退出，且 ``report.json`` 中三个结果的 ``passed`` 均为 ``true`` 时，表示本轮验证通过。报告包含验收阈值，``trace.json`` 记录实测高度、倾角和速度。

模型由仿真 PD 控制器驱动，MuJoCo 计算重力、接触和运动。数值失稳或仿真时间不连续时，程序立即终止检查。阻尼模式和恢复站立已覆盖 mock SDK 测试。五项指令在宇树固件中的实际行为均需真机验证。

可视化与结果
------------

运动检查通过时，报告中的 ``sdk_stop_estimate`` 为 ``below_thresholds``。请另行记录在现场观察到的运动和停稳情况。如果应用需要行进距离、转角或停止距离，请单独测量。

若 Gym 环境报告运动故障需重新连接，先确认真机已停稳，关闭该环境，再新建环境并调用 ``reset()``。

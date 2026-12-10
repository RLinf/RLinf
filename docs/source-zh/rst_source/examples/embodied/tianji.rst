天机 Marvin M6 接入
===================

本页把天机 Marvin M6 双臂机器人通过 ROS 2 接入 RLinf：先确认两条手臂都能上报关节状态，再配置 ``TianjiReachEnv-v1`` 做真机 rollout。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      关节位置 policy

   .. grid-item-card:: 算法
      :text-align: center

      仅环境（需自定义配置）

   .. grid-item-card:: 任务
      :text-align: center

      双臂关节到达

   .. grid-item-card:: 硬件
      :text-align: center

      Marvin M6 · ROS 2 driver · 相机

| **你将完成：** 安装 → 启动 ROS 2 driver → 运行硬件自检 → 配置 reach 环境。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · Marvin 的 ROS 2 driver（见下文第 2 步）。

任务
~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - 任务
     - 配置 / 入口
     - 说明
   * - 硬件自检
     - ``check_robot_parts Tianji``
     - 连接两条手臂，读取关节状态后断开，全程不移动机器人。
   * - 关节到达
     - ``TianjiReachEnv-v1``
     - 双臂到达并保持 14 维关节目标，端到端检查控制链路。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 字段
     - 说明
   * - 观测
     - 14 个关节角（弧度），先左臂后右臂，按 URDF 顺序（``Joint1_L`` 到 ``Joint7_R``）；每台已配置的相机另有一张 ``128 x 128`` RGB 图像。
   * - 动作
     - 14 个绝对关节目标（弧度），先左臂后右臂，范围不超过 Marvin URDF 的关节限位。没有夹爪。
   * - 奖励
     - 每个关节与目标的误差都在 ``reward_threshold``\ （``0.05`` rad）以内时为 ``1.0``；设置 ``use_dense_reward: true`` 时为负的关节距离。两种模式下，到达成功都会结束 episode。
   * - 提示词
     - ``reach a dual-arm joint configuration``

关节名、顺序和单位都与 Marvin M6 URDF 一致。在加载同一份 URDF 的仿真器里训练的 policy，到真机上看到的是同样的数值。

硬件与安全
----------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 组件
     - 要求
   * - 机器人
     - 天机 Marvin M6，两条 7 自由度机械臂。
   * - ROS 2 driver
     - 发布两条手臂的关节状态，并为每条手臂运行一个关节轨迹控制器。
   * - 控制 PC
     - 与 driver 在同一 ROS 2 网络中的 Linux 主机，已安装 ROS 2，不需要 GPU。
   * - 相机
     - 每条手臂的腕部相机和立柱上方的头部相机（``realsense``、``zed`` 或 ``lumos``）。rollout 至少需要 ``main_image_key`` 指定的那台相机；硬件自检不需要相机。
   * - 训练节点（可选）
     - 同一网络中的 Linux GPU 服务器，用于多节点 rollout 和训练。

.. warning::

   急停按钮要放在手边。创建 ``TianjiReachEnv-v1`` 时，\ **两条手臂会同时**\ 以最高 30 deg/s 的速度移动到 ``reset_joint_qpos``\ （默认全零）。之后每次 episode reset 都会做同样的动作，包括 rollout 开始时的第一次 reset。请先清空两条手臂周围的空间，并把 ``reset_joint_qpos`` 设成确认过的姿态。``reset_on_init: false`` 只会跳过创建环境时的那次移动。

URDF 限位只管每个关节不超出行程，挡不住一条手臂撞上另一条手臂、立柱或相机支架。请把 ``joint_limit_low`` 和 ``joint_limit_high`` 收窄到确认无碰撞的范围；超出这个范围的 reset 姿态和目标姿态，环境会直接拒绝。

driver 超过 1 s 没有发布关节状态时，RLinf 停止下发运动指令。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: 机器人控制节点

      **1. 安装**

      ``rclpy`` 依赖宿主机 ROS 2 中编译好的扩展，所以虚拟环境要用和 ``/usr/bin/python3`` 相同的 Python 版本：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         ROS_PY=$(/usr/bin/python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
         rlinf install --no-flash-attn embodied --env dummy --python "$ROS_PY"

      ``dummy`` 环境不带相机 SDK，要另外安装默认相机类型使用的 RealSense SDK。加载 ROS 2 和虚拟环境，装好相机 SDK，再确认这些包都能正常导入。把 ``<distro>`` 换成你的 ROS 2 版本，例如 ``humble`` 或 ``jazzy``：

      .. code-block:: bash

         source /opt/ros/<distro>/setup.bash
         source .venv/bin/activate
         uv pip install pyrealsense2
         python -c "import rclpy, control_msgs.action, trajectory_msgs.msg, pyrealsense2"

      在这个节点上执行 ``ray start`` 之前，也要先 source 这两个脚本，Ray worker 才能用上 ROS 2。

      **2. 启动 ROS 2 driver**

      启动 Marvin 的 ROS 2 driver，然后列出它提供的接口：

      .. code-block:: bash

         ros2 action list | grep follow_joint_trajectory
         ros2 topic echo /joint_states --once

      RLinf 默认使用下面这些名字：

      .. list-table::
         :header-rows: 1
         :widths: 30 35 35

         * - 接口
           - 左臂
           - 右臂
         * - 轨迹 action
           - ``/left_arm_controller/follow_joint_trajectory``
           - ``/right_arm_controller/follow_joint_trajectory``
         * - 关节状态 topic
           - ``/joint_states``
           - ``/joint_states``
         * - 关节名
           - ``Joint1_L`` ... ``Joint7_L``
           - ``Joint1_R`` ... ``Joint7_R``

      两条手臂可以发布在同一个 topic 上，也可以分开发布，顺序不限。driver 用的名字不一样时，在 hardware 配置的 ``arm_settings`` 下按手臂改掉即可：

      .. code-block:: yaml

         hardware:
           type: Tianji
           configs:
             - node_rank: 0
               robot_ip: 192.168.1.190
               arm_settings:
                 left:
                   trajectory_action: /left_arm_controller/follow_joint_trajectory
                   joint_states_topic: /joint_states
                 right:
                   trajectory_action: /right_arm_controller/follow_joint_trajectory
               head_camera_serials: [<serial>]

      ``robot_ip`` 只作记录，手臂实际通过 ROS 2 访问。``<serial>`` 是相机序列号。腕部相机用 ``left_camera_serials`` 和 ``right_camera_serials`` 配置。

      **3. 硬件自检**

      检查两条手臂能否连接、上报关节状态并正常断开。这条命令不会移动手臂：

      .. code-block:: bash

         python -m toolkits.realworld_check.check_robot_parts Tianji \
           --arg robot_ip=192.168.1.190 --arg node_rank=0

      它会打印每条手臂的关节位置和速度，最后确认所有零部件都已断开。加上 ``--mock`` 可以在没有硬件时跑同样的检查。

      **4. 配置 reach 环境**

      实验的环境配置用 ``examples/embodiment/config/env/tianji_reach.yaml``。第 2 步的 hardware 块放到 ``cluster.node_groups[].hardware`` 下。在环境的 ``override_cfg`` 里设置 ``reset_joint_qpos`` 和 ``target_joint_qpos``，各 14 个值，先左臂。机器人节点和 GPU 节点分开部署时，见 :doc:`双节点机器人 + GPU Ray 配置 <../../guides/realworld_robot>`。

可视化与结果
------------

在 TensorBoard 中看 ``env/success_once`` 判断是否到达成功，其他指标见 :doc:`训练指标 </rst_source/reference/metrics>`。

故障排查
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 现象
     - 处理
   * - ``Trajectory action ... is not available``
     - 先启动 driver，或把 ``trajectory_action`` 设成 ``ros2 action list`` 里显示的名字。确认两台主机的 ``ROS_DOMAIN_ID`` 相同。
   * - ``No /joint_states carrying [...]``
     - topic 里找不到这条手臂预期的关节名。对照 ``ros2 topic echo`` 的输出，在 ``arm_settings`` 下改这条手臂的关节名或 topic。
   * - ``refusing to command motion``
     - driver 已停止发布关节状态。检查 driver 和网络后重新连接。
   * - ``was rejected`` 或 ``finished unsuccessfully``
     - 控制器拒绝或中止了 goal，例如处于保护性停止。在机器人上清除故障后重新连接。
   * - ``import rclpy`` 失败
     - 用 ``--python "$ROS_PY"`` 重建 ``.venv``，并在激活 ``.venv`` 前先 source ROS 2。

新增真机任务
------------

要在这两条手臂上做操作任务，参照 :doc:`新增真机任务 </rst_source/extending/new_task>`。

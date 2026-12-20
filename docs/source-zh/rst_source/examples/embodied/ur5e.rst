UR5e 配置与控制
================

用 SpaceMouse 采集 UR5e 演示数据，微调 OpenPI π₀.₅，在真机上评估模型并用 HG-DAgger 在线纠正动作。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 机器人
      :text-align: center

      UR5e · Robotiq 2F-85

   .. grid-item-card:: 传感器与遥操作
      :text-align: center

      Orbbec Femto Bolt RGB · SpaceMouse

   .. grid-item-card:: 工作流程
      :text-align: center

      LeRobot 数据采集 · OpenPI π₀.₅ 微调与评估 · HG-DAgger

   .. grid-item-card:: 硬件
      :text-align: center

      Linux 控制主机 · 训练和推理使用 NVIDIA GPU

| **前置条件：** 将上方设备和实体键盘接到 Linux 控制主机。夹爪通过 USB–RS485 连接，控制主机需能访问 UR5e 控制器。系统依赖见 :doc:`安装 </rst_source/start/installation>`。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - 字段
     - 格式
   * - 观测
     - ``main`` 视角的 RGB 图像和 7 维状态。状态依次为夹爪开度、XYZ 位置和 xyz Euler 角。位置和姿态以复位完成时测得的 TCP 位姿为参考，开度和位置用米表示，角度用弧度表示。
   * - 动作
     - 7 个归一化值。在当前工具坐标系下，前 6 个值分别表示 XYZ 位移和 roll/pitch/yaw 增量，最后一个值控制夹爪。默认输入 ≤ −0.5 时闭合，≥ +0.5 时张开。
   * - 奖励
     - 操作者标记每条 episode 的结果。SFT 使用成功的演示。
   * - 提示词
     - 用 ``task_description`` 描述任务，采集和评估时使用同一条指令。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: 1. 安装与硬件检查

      **安装环境。** 在需要运行本流程的主机上克隆 RLinf，再安装并激活 UR5e 和 OpenPI 环境：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env ur5e && source .venv/bin/activate

      **检查控制器。** 在 PolyScope 中设置 TCP 和负载，并按 `ur_rtde 控制器配置指南 <https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/environment_setup.html>`_ 开启网络服务。控制主机需能访问 Dashboard（29999）、Primary 和 Secondary（30001 和 30002）、实时接口（30003）及 RTDE（30004）。开启控制会话前，将控制器切换到 Remote Control 模式，并确认状态为 NORMAL / RUNNING。

      可先用模拟设备确认 RLinf 能创建机器人并读到预期的观测，这一步可以离线完成：

      .. code-block:: bash

         python -m toolkits.realworld_check.check_robot_parts UR5e --mock \
           --arg robot_ip=192.168.56.101 --arg node_rank=0

      将下列示例 IP 换成控制器地址。这个命令仅读取 RTDE 反馈，不会开启控制会话：

      .. code-block:: bash

         python -m toolkits.realworld_check.test_ur_controller \
           --robot-ip 192.168.56.101 --receive-only --frequency 10 --samples 10

      命令会输出 10 个 RTDE 样本。要记录复位位姿时，把 ``--receive-only`` 换成 ``--read-only``，记录输出中的 ``TCP pose (m, xyz Euler rad)``。此模式会独占控制会话，仅打印当前位姿。

      **检查 Orbbec RGB 图像。** UR5e 安装脚本会一并安装相机 SDK。按 :doc:`Orbbec 相机指南 <franka_orbbec>` 的序列号查询和 RGB 检查步骤确认相机可用。Linux 无法打开相机时，按 `Orbbec Linux 设备权限指南 <https://orbbec.github.io/pyorbbecsdk/zh_CN/source/2_installation/registration_script.html>`_ 配置 udev 规则。

      .. dropdown:: URSim 与伺服周期

         用仿真检查控制器时，将 URSim e-Series 配置成 UR5。按 `URSim 网络配置说明 <https://github.com/UniversalRobots/Universal_Robots_Client_Library/blob/master/doc/setup/ursim_docker.rst>`_ 开放控制器接口，再参考 `ur_rtde 实时配置指南 <https://sdurobotics.gitlab.io/ur_rtde/pages/core_concepts/guides/realtime_setup.html>`_，在预期负载下检查控制主机的伺服周期。

   .. tab-item:: 2. 遥操作与数据采集

      在 ``examples/embodiment/config/realworld_ur5e_collect_data.yaml`` 中填写硬件参数、相机映射和采集条数。任务指令、复位位姿和工作空间范围填在共用的环境配置 ``examples/embodiment/config/env/realworld_ur5e_collect.yaml`` 的 ``override_cfg`` 下。

      .. list-table::
         :header-rows: 1
         :widths: 37 63

         * - 配置项
           - 填写内容
         * - 控制器和夹爪
           - 在 ``robot_ip`` 填控制器 IP，在 ``gripper_connection`` 填 USB–RS485 设备路径。
         * - 相机
           - 在 ``camera_serials`` 中填相机序列号。在 ``env.eval.override_cfg.camera_names`` 中将同一个序列号映射为 ``main``。
         * - 复位和工作空间
           - 填写 ``reset_ee_pose``、``ee_pose_limit_min``、``ee_pose_limit_max``。三个字段都按 UR 基座坐标系的 [x, y, z, rx, ry, rz] 填写，位置用米，姿态用 xyz Euler 弧度。复位位姿须在配置范围内。
         * - 采集任务
           - 在 ``task_description`` 填任务指令，用 ``runner.num_data_episodes`` 指定要保存的成功 episode 数量。

      .. dropdown:: 相机、输入设备和复位选项

         有桌面显示环境时，可以开启 ``env.eval.override_cfg.enable_camera_player`` 检查相机构图，用 ``camera_crop_regions`` 调整裁剪区域。默认记录 224 × 224 的 RGB 图像。修改频率时，采集频率和数据集帧率需保持一致。

         运行采集程序的 Linux 用户需要能访问 SpaceMouse、相机、串口适配器和键盘。采集程序通过 Linux evdev 读取实体设备。自动识别选错键盘时，用 ``env.eval.keyboard_device`` 指定设备。

         采集时复位默认保持夹爪开合状态。开启 ``open_gripper_on_reset`` 可以在 TCP 回位前松开夹爪。

      .. warning::

         Robotiq 夹爪激活时可能开合，启动采集时机械臂会回到复位位姿。请先清空工作空间，确认回位路径畅通，并确保急停按钮触手可及。

      在仓库根目录启动采集：

      .. code-block:: bash

         rlinf collect realworld_ur5e_collect_data

      推拉或转动 SpaceMouse 控制末端平移或旋转，左键闭合夹爪，右键张开。在键盘上按 **a** 开始记录，按 **b** 标记分段，按 **c** 保存成功的 episode。记录中再次按 **a** 会丢弃这一条。

      每次保存成功的 episode 后，机械臂会回到复位位姿。开始下一条前先把操作对象放回起始位置。单环境采集的数据集保存在本次运行日志目录下的 ``lerobot_dataset/rank_0/id_0/``。正式采集前，先检查一条演示。

   .. tab-item:: 3. 微调与评估

      **准备数据与权重。** 将上一步的数据集复制到训练主机的 ``./data/ur5e_dataset``。确认该目录下有 ``data/`` 和 ``meta/info.json``，然后在仓库根目录计算归一化统计：

      .. code-block:: bash

         HF_LEROBOT_HOME="$PWD" python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_ur5e --repo-id data/ur5e_dataset

      本例将统计文件写到 ``./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json``。如果换了数据目录，以命令打印的路径为准。

      在 :doc:`OpenPI SFT <sft_openpi>` 的 **LIBERO (π₀.₅ / π₀)** 标签页找到第 3 步“将官方 JAX 基座权重转为 FP32”，执行其中的 ``gsutil`` 命令下载 π₀.₅ 基座权重。

      运行转换命令前，用 ``--input-norm-stats`` 指定上一步算出的 UR5e 统计文件，用 ``--output-norm-stats`` 指定输出路径 ``./pi05_base_openpi/data/ur5e_dataset/norm_stats.json``。将 ``--action-horizon`` 设为 20，动作维度（32）、最大 token 数（200）和权重输出目录（``./pi05_base_openpi``）沿用示例值。

      **训练。** 在 ``examples/sft/config/realworld_ur5e_sft_openpi_pi05.yaml`` 中按训练主机调整 batch size 和 GPU 分配。启动时在命令行传入三个本地路径：

      .. code-block:: bash

         rlinf train realworld_ur5e_sft_openpi_pi05 \
           data.train_data_paths="$PWD/data/ur5e_dataset" \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      checkpoint 保存在带时间戳的训练日志目录下，子目录为 ``ur5e_openpi_sft/checkpoints/``。

      **评估。** 把选定的 checkpoint 目录和训练使用的统计文件复制到控制主机。将 checkpoint 放在 ``./checkpoints/ur5e_openpi_sft/`` 下，把命令里的步数换成实际保存的步数。统计文件沿用训练主机的相对路径。

      在 ``evaluations/realworld/realworld_ur5e_openpi_pi05_eval.yaml`` 中填好硬件和任务指令。评估从上面的共用环境配置读取复位位姿和工作空间范围。保持相机视角、动作比例与控制频率和采集时一致。评估模板会在 TCP 回位前张开夹爪。

      确认机械臂回位路线畅通、急停按钮在手边，再启动评估：

      .. code-block:: bash

         rlinf eval realworld_ur5e_openpi_pi05_eval \
           rollout.model.model_path=./checkpoints/ur5e_openpi_sft/global_step_30000 \
           rollout.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      在实体键盘上按 **a** 启动 policy，按 **c** 标记成功，按 **b** 标记失败。标记结果后，评估结束当前 episode 并复位 TCP。把操作对象放回起始位置后再开始下一次评估。按 Ctrl-C 退出。

   .. tab-item:: 4. 在线 HG-DAgger

      按 :doc:`多节点指南 <../../guides/multi_node>` 搭建双节点 Ray 集群。节点 0 训练动作专家，节点 1 负责推理和控制 UR5e。两个节点都要能从相同路径读取 SFT 权重和归一化统计文件。

      在 ``examples/embodiment/config/realworld_ur5e_hg_dagger_openpi.yaml`` 中沿用评估时的硬件和任务设置。如需指定键盘，将 ``env.train.keyboard_device`` 设为节点 1 上的设备路径。机械臂回位前会先松开夹爪。确认复位路径安全后，在节点 0 启动训练。

      .. code-block:: bash

         rlinf train --async realworld_ur5e_hg_dagger_openpi \
           actor.model.model_path=./checkpoints/ur5e_openpi_sft/global_step_30000 \
           actor.model.openpi_data.norm_stats_path=./assets/pi05_ur5e/data/ur5e_dataset/norm_stats.json

      在键盘上按 **a** 启动 policy。按 SpaceMouse 左键接管机械臂，接管时按右键切换夹爪开合。再按一次左键交还控制权，机械臂会保持原位，直到 policy 输出下一组动作。

      按 **b** 丢弃失败的 episode，按 **c** 标记成功。机械臂复位后，按 **a** 开始下一轮。

      每隔 100 个控制步，采集端将已完成的成功 episode 发往节点 0，保存在 ``online_lerobot`` 目录。每个训练窗口包含 10 步，除填充步外的每一步都必须由你接管。可在 TensorBoard 的 ``train/lerobot_dataset/logical_samples`` 查看这类窗口的数量。

结果与排错
----------

用 TensorBoard 查看训练损失，指标含义见 :doc:`训练指标 <../../reference/metrics>`。

.. code-block:: bash

   tensorboard --logdir ./logs

评估录像保存在本次运行的日志目录。可回放录像确认任务完成情况和相机构图。启动器的共用设置见 :ref:`真机评测配置参考 <realworld-eval-config>`。

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 检查方法
   * - 找不到相机
     - 单独测试 Orbbec RGB 采集，核对相机序列号和 Linux 设备权限。
   * - 键盘没有响应
     - 检查选中的输入设备，以及运行用户是否有权限读取对应的 evdev 节点。
   * - 评估无法加载模型
     - 确认 checkpoint 目录包含 ``actor/model_state_dict/full_weights.pt``，并核对统计文件是否与训练时一致。

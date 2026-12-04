Franka 灵巧手
=============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/dexhand.jpg
   :align: center
   :width: 80%

   装配睿研五指灵巧手用于真机操作的 Franka 机械臂。

概览
----

在装配睿研五指灵巧手的 Franka 机械臂上运行遥操作、多视角奖励模型训练、示教数据采集与异步 RLPD。整套流程沿用 Franka 双节点集群架构，仅需切换末端执行器、SpaceMouse 加数据手套遥操作、12 维动作空间与多视角奖励配置。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 机器人
      :text-align: center

      Franka Emika Panda + 睿研五指灵巧手

   .. grid-item-card:: 传感器与遥操作
      :text-align: center

      多视角 RealSense · SpaceMouse · 数据手套

   .. grid-item-card:: 流程
      :text-align: center

      奖励标注 → 奖励模型 → 示教采集 → RLPD

   .. grid-item-card:: 硬件
      :text-align: center

      控制节点 + NVIDIA GPU 节点

任务
~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 34 46

   * - 阶段
     - 配置
     - 说明
   * - 奖励标注
     - ``dexhand_reward_model``
     - 用 SpaceMouse 右键采集多视角成功/失败帧（见 :doc:`dexhand_collection`）。
   * - 奖励模型
     - ``dexhand_reward_training``
     - 按指定相机顺序训练多视角 ResNet 奖励模型（见 :doc:`dexhand_collection` 与 :doc:`franka_reward_model`）。
   * - 示教采集
     - ``realworld_collect_dexhand_data``
     - 用 SpaceMouse、数据手套与奖励模型判定采集示教数据（见 :doc:`dexhand_collection`）。
   * - 在线 RLPD
     - ``realworld_dexpnp_rlpd_cnn_async``
     - 结合多视角奖励信号异步训练 12 维机械臂与灵巧手 CNN policy。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 字段
     - 说明
   * - 观测
     - 多视角 RealSense RGB 图像（如 ``wrist_1`` 与 ``global``）、机械臂本体状态及实测 6 自由度睿研灵巧手位置。
   * - 动作
     - 6 维 Franka 笛卡尔末端动作加 6 维归一化睿研手指目标，范围 ``[0, 1]``\ （依次对应拇指旋转、拇指弯曲、食指、中指、无名指、小指）。
   * - 奖励
     - 启用 ``standalone_realworld`` 的多视角 ResNet 奖励模型（``reward.model.camera_keys``）或目标位姿判定。
   * - 提示词
     - ``examples/embodiment/config/env/realworld_dex_pnp.yaml`` 中的任务指令。

硬件与安全准备
--------------

准备一台装配 USB 串口睿研五指灵巧手的 Franka 机械臂、配套 PSI 数据手套、SpaceMouse、多台 Intel RealSense 相机、Franka 控制节点与 NVIDIA GPU 训练节点。先按 :doc:`franka` 完成固件检查、实时内核准备、FCI 激活与双节点 Ray 集群搭建。

.. warning::

   每次真机运行都须由操作员全程看护，并将急停按钮放在随手可及的位置。启动遥操作或自主 RL 前清空工作区，确认当前用户对灵巧手与数据手套串口（``/dev/ttyUSB*``、``/dev/ttyACM*``）具备读写权限，并先设置保守的手指限位。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: Franka + 睿研灵巧手

      **1. 安装依赖**

      在 Franka 控制节点与 GPU 训练节点安装 ``franka`` 环境。安装脚本会自动拉取外部依赖包 ``RLinf-dexterous-hands[glove]>=0.2.0``，提供解耦的数据手套驱动、重定向管线以及睿研灵巧手实测反馈接口：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env franka && source .venv/bin/activate

      如果复用旧版 ``franka`` 环境，先升级外部灵巧手依赖包以启用解耦管线与反馈检查参数：

      .. code-block:: bash

         pip install -U "RLinf-dexterous-hands[glove]>=0.2.0"

      Franka 机械臂默认使用 ``franky`` 后端。如需在 Ubuntu 20.04 上通过 ROS Noetic 与 ``serl_franka_controllers`` 控制机械臂，按 :doc:`franka` 在控制节点安装 ``franka-ros`` 环境，并在 ``cluster.node_groups[*].hardware.configs[*]`` 中添加 ``backend: franka_ros``。

      **2. 检查硬件并配置遥操作**

      将 Franka 切换至引导模式并移到任务目标位姿，在 Franka Desk 中解锁 FCI，然后运行控制器自检脚本（在交互提示中输入 ``getpos_euler`` 读取位姿；使用 ROS 后端时附加 ``--backend franka_ros``）：

      .. code-block:: bash

         python -m toolkits.realworld_check.test_franka_controller \
           --robot-ip ROBOT_IP \
           --end-effector-type ruiyan_hand \
           --hand-port /dev/ttyUSB0

      在 ``cluster.node_groups[*].hardware.configs[*]`` 下声明睿研灵巧手：

      .. code-block:: yaml

         cluster:
           node_groups:
             - label: franka
               node_ranks: 1
               hardware:
                 type: Franka
                 configs:
                   - robot_ip: ROBOT_IP
                     node_rank: 1
                     # backend: franka_ros  # 可选：默认使用 franky
                     end_effector_type: ruiyan_hand
                     end_effector_config: {port: /dev/ttyUSB0, require_feedback: true}

      在 ``env.train`` 或 ``env.eval`` 下配置 ``teleop`` 与 ``glove_config``：

      .. code-block:: yaml

         env:
           train:
             teleop:
               - spacemouse: {left_button_mode: toggle}
               - glove
             glove_config:
               pipeline_config:
                 glove: {type: psiglove_2, side: left, port: /dev/ttyACM0, baudrate: 115200}
                 retargeting: {type: channel_linear}
                 hand: {type: ruiyanhand, side: left}
               release_behavior: policy
               intervention_mode: relative

      ``pipeline_config`` 既可直接写内联字典（如上），也可填外部 YAML 文件路径，内部包含相互独立的 ``glove``、``retargeting`` 与 ``hand`` 三段配置。依赖包自带 ``builtin:psiglove_1_ruiyan_left`` 与 ``builtin:psiglove_2_ruiyan_left`` 两份示例配置。``psiglove_2`` 的标定是在一副手套上实测的参考 ADC 端点，使用自己的手套时请复制配置并重新测量 ``retargeting.mapping_file``。

      遥操作中，SpaceMouse 旋钮控制机械臂 6 维笛卡尔运动，数据手套控制 6 维手指动作：

      - **左键**：控制灵巧手干预开关。``left_button_mode: hold``\ （默认）在按住期间接入数据手套；``left_button_mode: toggle`` 每次点按切换锁定状态。
      - **右键**：启用 ``right_button_labels_only: true`` 后用于奖励采集时的正样本标注；启用 ``right_button_ends_episode: true`` 后点击即以手动失败终止当前回合。

      **3. 采集数据并启动在线 RLPD**

      按 :doc:`dexhand_collection` 依次完成多视角奖励帧采集、离线检查与裁剪、多视角 ResNet 奖励模型训练以及示教数据采集。

      ``realworld_dexpnp_rlpd_cnn_async.yaml`` 默认使用 **2 节点**\ （``cluster.num_nodes: 2``：GPU 训练节点为 rank 0，Franka 控制节点为 rank 1）。填好机械臂 IP、串口、相机序列号、示教 buffer 路径与多视角奖励权重（确认 ``reward.model.camera_keys`` 一致且开启 ``reward.standalone_realworld: True``），按 :doc:`franka` 拉起双节点 Ray 集群后，在 GPU 主节点启动训练：

      .. code-block:: bash

         bash examples/embodiment/run_realworld_async.sh realworld_dexpnp_rlpd_cnn_async

      配置了 ``reward.model.camera_keys`` 后，RLinf 会自动将这组有序相机名称透传为环境的 ``reward_camera_keys``，确保奖励推理读取的视角与训练一致。

      .. dropdown:: 进阶配置（可选）

         **自带配置文件**

         .. list-table::
            :header-rows: 1
            :widths: 52 48

            * - 配置文件
              - 用途
            * - ``examples/reward/config/dexhand_reward_model.yaml``
              - SpaceMouse 右键多视角奖励帧采集，按回合划分训练与验证集。
            * - ``examples/reward/config/dexhand_reward_training.yaml``
              - 按 ``camera_keys`` 训练多视角 ResNet 奖励模型。
            * - ``examples/embodiment/config/realworld_collect_dexhand_data.yaml``
              - 睿研灵巧手示教采集，支持手套遥操作、奖励模型确认与可选跨节点同步。
            * - ``examples/embodiment/config/realworld_dexpnp_rlpd_cnn_async.yaml``
              - 双节点异步 RLPD CNN 训练，集成多视角奖励推理与左键门控干预。
            * - ``examples/embodiment/config/env/realworld_dex_pnp.yaml``
              - 灵巧手抓放环境默认配置（``main_image_key: wrist_1``）。

         **灵巧手与数据手套完整调优示例**

         .. code-block:: yaml

            end_effector_config:
              port: /dev/ttyUSB0
              baudrate: 460800
              motor_ids: [1, 2, 3, 4, 5, 6]
              default_velocity: 2000
              default_current: 800
              default_state: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
              command_interval_s: 0.001
              require_feedback: true

            glove_config:
              pipeline_config: builtin:psiglove_2_ruiyan_left
              frequency: 60
              joint_lower_limits: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
              joint_upper_limits: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
              max_delta_per_step: 0.1
              release_behavior: hold
              intervention_mode: relative

         **灵巧手与数据手套关键配置项**

         .. list-table::
            :header-rows: 1
            :widths: 30 70

            * - 配置项
              - 作用
            * - ``command_interval_s``
              - 电机串口指令之间的间隔秒数（默认 ``0.001``）。
            * - ``require_feedback``
              - 任一电机缺少实测反馈或数据过期时立即报错（默认 ``false``）。
            * - ``joint_lower_limits`` / ``joint_upper_limits``
              - 长度为 6 的 ``[0, 1]`` 归一化关节限位，约束重定向后的手指目标。
            * - ``max_delta_per_step``
              - 单环境步允许的手指最大归一化变化量。
            * - ``release_behavior``
              - ``hold`` 在空闲时保持最后一次手套指令；``policy`` 在松开干预后交回 policy 控制。
            * - ``intervention_mode``
              - ``relative`` 接管时以当前实测手部位置叠加手套增量；``absolute`` 直接跟踪手套目标。

         **相机命名与裁剪区域**

         未填写 ``camera_names`` 时，已启用的相机按 ``camera_serials`` 顺序命名为 ``wrist_1``、``wrist_2`` 等。按序列号自定义名称与裁剪区域：

         .. code-block:: yaml

            camera_names:
              "SERIAL1": wrist_1
              "SERIAL2": global
            camera_crop_regions:
              "SERIAL1": [0.2, 0.1, 0.9, 0.8]

         保持 ``main_image_key`` 和 ``reward.model.camera_keys`` 与 ``camera_names`` 中的启用相机名称一致。

结果与常见问题
--------------

在 TensorBoard（``tensorboard --logdir ./logs``）中查看 ``env/success_once``、奖励模型预测概率与 SAC loss，日志配置见 :doc:`训练指标 <../../reference/metrics>`。

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 现象
     - 解决方法
   * - 打开 ``/dev/ttyUSB0`` 或 ``/dev/ttyACM0`` 提示权限不足
     - 将当前用户加入 ``dialout`` 组（``sudo usermod -aG dialout "$USER"``）并重新登录，再核对 ``end_effector_config`` 与 ``glove_config.pipeline_config`` 中的串口路径。
   * - 灵巧手手指不跟随数据手套动作
     - 触发 SpaceMouse 左键（按 ``left_button_mode`` 长按或点按切换），并检查 ``glove_config.pipeline_config`` 中的手套型号、左右手设置与串口是否正确。
   * - 启动时提示需要 ``RLinf-dexterous-hands>=0.2.0``，或因 ``command_interval_s``、``require_feedback`` 报错
     - 在控制节点执行 ``pip install -U "RLinf-dexterous-hands[glove]>=0.2.0"``；如提示实测反馈过期或缺失，检查串口连线与电机 ID 配置。
   * - 奖励模型拒绝加载权重或读取视角错位
     - 确认 ``reward.model.camera_keys`` 与奖励训练时的相机名称及顺序完全一致，且所有目标相机均列在 ``camera_serials`` 中。

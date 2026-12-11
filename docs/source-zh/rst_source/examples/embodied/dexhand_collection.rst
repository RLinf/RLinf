Franka 灵巧手数据采集
=====================

概览
----

在装配睿研五指灵巧手的 Franka 机械臂上完成多视角奖励标注、离线数据检查、多视角 ResNet 奖励模型训练以及奖励引导的示教采集。仅靠机械臂末端位姿无法判断灵巧操作是否成功时，按本流程构建基于多视角视觉的奖励闭环。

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

      标注 → 数据检查 → 训练奖励 → 采集示教

   .. grid-item-card:: 硬件
      :text-align: center

      控制节点 + NVIDIA GPU 节点

任务
~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 34 46

   * - 阶段
     - 入口 / 工具
     - 说明
   * - 奖励标注
     - ``dexhand_reward_model``
     - 用 SpaceMouse 右键采集同步多视角帧，并按完整回合切分 ``train.pt`` 与 ``val.pt``。
   * - 数据检查
     - ``toolkits.dexhand``
     - 离线回看标注帧并剔除误标或模糊样本。
   * - 奖励训练
     - ``dexhand_reward_training``
     - 按 ``camera_keys`` 顺序用二元交叉熵训练多视角 ResNet 分类器。
   * - 示教采集
     - ``realworld_collect_dexhand_data``
     - 通过双节点奖励服务判定成功，支持回合间暂停与跨节点 SHA-256 同步。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 字段
     - 说明
   * - 观测
     - 按序堆叠的 uint8 RGB 多视角图像（``[V, H, W, 3]``，默认 ``camera_keys: [wrist_1, global]``）、机械臂本体状态及实测 6 自由度睿研灵巧手位置。
   * - 动作
     - 6 维 Franka 笛卡尔末端动作加 6 维 ``[0, 1]`` 归一化睿研手指目标。
   * - 奖励
     - 奖励采集阶段由 SpaceMouse 右键打标；示教采集阶段由多视角 ResNet 预测概率经阈值确认。
   * - 提示词
     - ``examples/embodiment/config/env/realworld_dex_pnp.yaml`` 中的任务指令。

硬件与安全准备
--------------

开始采集前，先完成基础环境安装（:doc:`../../start/installation`）以及 :doc:`franka_dexhand` 中的 Franka 与睿研灵巧手配置，包含 ``RLinf-dexterous-hands[glove]>=0.2.0`` 与 ``glove_config.pipeline_config``。

已启用的相机默认按 ``camera_serials`` 顺序命名为 ``wrist_1``、``wrist_2`` 等，也可在 ``override_cfg.camera_names`` 中重命名。``camera_keys`` 中的每个视角都须对应一台已启用相机。

.. warning::

   每次真机运行都须由操作员全程监控，保持急停按钮触手可及。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: 睿研多视角数据流程

      **1. 采集多视角奖励帧**

      在 Franka 控制节点（单节点 Ray 集群）使用 ``examples/reward/config/dexhand_reward_model.yaml`` 启动奖励帧采集：

      .. code-block:: bash

         bash examples/reward/realworld_collect_process_dataset.sh dexhand_reward_model

      - 按住 SpaceMouse 右键将采集到的帧标为正样本（``1``），松开则标为负样本（``0``）；右键不会提前结束回合。
      - 通过 SpaceMouse 旋钮、左键（按 ``left_button_mode`` 长按或点按切换）与数据手套在多个回合中覆盖失败过程与任务完成状态。
      - 正样本数达到 ``runner.num_success_frames``\ （默认 ``200``）后保存当前帧并立即停止。按 ``Ctrl+C`` 会在当前步完成后安全落盘已有帧。

      脚本输出到带时间戳的运行目录 ``logs/<YYYYmmdd-HH:MM:SS>-dexhand_reward_model/``\ （下文记为 ``<reward_run_dir>``）。每个回合保存至 ``<reward_run_dir>/raw_episodes/``，采集结束后自动按回合切分为 ``<reward_run_dir>/train.pt`` 与 ``val.pt``。

      **2. 离线检查数据（可选）**

      并排回看原始回合帧，剔除误标或模糊样本。检查窗口需要桌面环境；无桌面的机器上可加 ``--dry-run``\ ，只校验文件：

      .. code-block:: bash

         python -m toolkits.dexhand.review_classifier_data \
           --input <reward_run_dir>/raw_episodes \
           --output-dir ./logs/reviewed_reward

      检查完成后，将一个或多个 ``camera_keys`` 与预处理元数据一致的 ``episode_*.pt`` 目录重新切分为 ``train.pt`` 与 ``val.pt``：

      .. code-block:: bash

         python -m examples.reward.preprocess_reward_dataset \
           --raw-format labeled_frames \
           --raw-data-path ./logs/reviewed_reward/review_<timestamp> \
           --output-dir ./logs/processed_reward

      **3. 训练多视角 ResNet 奖励模型**

      将 ``train.pt`` 与 ``val.pt`` 复制到 GPU 节点（或放入共享存储），使用 ``examples/reward/config/dexhand_reward_training.yaml`` 启动训练：

      .. code-block:: bash

         bash examples/reward/run_reward_training.sh dexhand_reward_training \
           data.train_data_paths=<reward_run_dir>/train.pt \
           data.val_data_paths=<reward_run_dir>/val.pt

      若已在第 2 步重新生成数据集，则改为传入 ``./logs/processed_reward/train.pt`` 与 ``val.pt``。训练输出到 ``logs/<YYYYmmdd-HH:MM:SS>-dexhand_reward_training/``\ （下文记为 ``<train_run_dir>``）。

      奖励模型用共享 ResNet 主干编码各相机视角，拼接特征后输出任务成功概率。部署时的相机顺序与图像预处理须与训练保持一致。

      **4. 采集奖励引导的示教数据**

      按 :doc:`../../guides/realworld_robot` 搭建连接 Franka 控制节点（rank 0）与 GPU 节点（rank 1）的双节点 Ray 集群。在 ``examples/embodiment/config/realworld_collect_dexhand_data.yaml`` 中配好机械臂 IP、串口、相机序列号与 ``reward.model.camera_keys``，在 GPU 节点上指定训练好的权重启动示教采集：

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_collect_dexhand_data \
           reward.model.model_path=<train_run_dir>/dexhand-reward-training/checkpoints/best_model/actor/model_state_dict/full_weights.pt

      奖励引导示教采集的关键运行特性如下：

      - **远程奖励推理**：奖励模型运行在 GPU 节点，Franka 控制节点无需安装训练依赖。
      - **成功判定与手动失败**：连续 ``success_hold_steps``\ （默认 3）步达到 ``reward.reward_threshold``\ （默认 0.9）即判定成功并结束回合。开启 ``right_button_ends_episode: True`` 时，点击 SpaceMouse 右键立即以手动失败终止当前回合。
      - **回合间暂停**：设置 ``runner.pause_between_episodes: True`` 可在每次复位前等待启动采集的终端中按回车，便于整理桌面场景；Ctrl+C 结束采集。

      .. dropdown:: 进阶配置（可选）

         **采集与奖励核心配置项**

         .. list-table::
            :header-rows: 1
            :widths: 40 60

            * - 配置项
              - 作用
            * - ``runner.label_source``
              - ``spacemouse_right`` 启用多视角右键标注；``keyboard`` 保持单视角 ``c`` / ``a`` 键盘标注。
            * - ``runner.camera_keys``
              - 堆叠为 ``[V, H, W, 3]`` 样本的有序相机名称（默认 ``[wrist_1, global]``）。
            * - ``reward.use_reward_model``
              - 与 ``reward.standalone_realworld: True`` 配合，在示教采集时调用 GPU 节点多视角奖励模型判成功。
            * - ``env.eval.override_cfg.enable_pose_reward``
              - 由标注或学习型奖励模型判定成功时设为 ``False``。
            * - ``env.eval.override_cfg.success_hold_steps``
              - 判定回合成功所需的连续正奖励步数。

         **检查工具快捷键**

         .. list-table::
            :header-rows: 1
            :widths: 28 72

            * - 按键
              - 操作
            * - ``n`` / ``p``\ （或方向键）
              - 切换下一帧或上一帧。
            * - ``g`` / ``b``
              - 保留或丢弃当前帧并自动前进。
            * - ``1`` / ``2`` / ``0``
              - 仅看标签 1、仅看标签 0 或查看全部帧。
            * - ``s`` / ``q``
              - 将保留帧保存到 ``review_<time>/``，或退出（存在未保存改动时先提示确认）。

         **检查结果与重新切分**

         - 每次保存会在输出目录下新建 ``review_<time>/``\ ，写入保留的帧、摘要和 PNG 预览。使用 ``--replace-inputs`` 时，工具先备份输入，再覆盖原文件。
         - 检查不会修改标签，没有看过的帧默认保留。
         - 默认按回合切分，同一回合不会拆开，所以 ``--val-split`` 按回合计数，且两个划分都要同时包含两类标签。``--split-by frame`` 改为按帧切分，但同一回合的相邻帧会同时落入两个划分，验证准确率会高估泛化能力。

结果与常见问题
--------------

奖励采集输出位于运行日志目录下的 ``raw_episodes/``、``train.pt`` 与 ``val.pt``；示教采集输出位于 ``demo_buffer/`` 与可选的 ``pickle_episode/``。

在 TensorBoard（``tensorboard --logdir ./logs``）中查看训练指标（见 :doc:`训练指标 <../../reference/metrics>`），准备好示教与奖励权重后前往 :doc:`franka_dexhand` 启动在线 RLPD。

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 现象
     - 解决方法
   * - 回合切分报错，提示某侧缺少标签 0 或标签 1
     - 多采集若干同时包含正负样本的回合；快速验证时可传 ``--split-by frame`` 按帧分层切分。
   * - 奖励模型加载 checkpoint 报错
     - 核对 ``reward.model.camera_keys``、``image_size`` 与 ``normalize`` 是否与 ``dexhand_reward_training`` 训练时完全一致。
   * - 跨节点同步提示目标文件已存在且内容不同
     - 更换新的 ``runner.logger.log_path`` 或清理目标节点上的冲突文件；内容完全一致的文件会自动跳过。

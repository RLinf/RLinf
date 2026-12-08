ARX X5
======

.. figure:: https://arx-global.us/assets/img/x5.webp
   :align: center
   :width: 80%
   :alt: ARX X5 机械臂

   ARX X5 机械臂。

用两只 PICO 手柄和三路 V4L2 RGB 相机采集双臂 ARX X5 示教数据，合并 LeRobot 数据集后在 GPU 主机上微调 OpenPI π₀.₅，再在双臂上评估，或通过 DAgger 用人工纠正的动作继续训练。

概览
----

本示例在 Ubuntu 24.04 控制主机上完成双臂 ARX X5 数据采集，在 GPU 主机上完成 OpenPI π₀.₅ SFT、评估和在线 DAgger。DAgger 使用双节点 Ray 集群。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 机器人
      :text-align: center

      2× ARX X5（``ARX5_beta`` SDK）

   .. grid-item-card:: 遥操作与相机
      :text-align: center

      PICO 双手柄 · 3 路 V4L2 RGB 相机

   .. grid-item-card:: 工作流
      :text-align: center

      PICO 数据采集 → OpenPI π₀.₅ SFT → 评估 / DAgger

   .. grid-item-card:: 硬件
      :text-align: center

      Ubuntu 24.04 控制主机 · 2 个 CAN 适配器 · GPU 主机（SFT、评估与 DAgger）

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 字段
     - 说明
   * - 观测
     - 1 路 224×224 RGB 主视角、2 路 224×224 RGB 腕部视角、按 ``[xyz, rot6d]`` 排列的 18 维双臂 TCP 位姿，以及 2 个归一化夹爪位置。
   * - 动作
     - 20 维绝对目标，顺序为 ``[left_xyz, left_rot6d, left_gripper, right_xyz, right_rot6d, right_gripper]``。
   * - 奖励
     - 按 PICO ``X`` 以 reward ``1`` 结束回合（采集时保存，评估与 DAgger 中记为成功）；按 PICO ``A`` 以 reward ``0`` 结束回合（采集时丢弃，评估与 DAgger 中记为失败）。
   * - 提示词
     - 采集与评估使用 ``env.eval.override_cfg.task_description``\ ，DAgger 训练使用 ``env.train.override_cfg.task_description``\ ，均需与 SFT 的任务描述一致。

硬件与安全准备
--------------

将两台 ARX X5 通过 CAN 适配器接入主机，连接顶部与双腕三路 V4L2 RGB 相机，并按 :ref:`PICO / XRoboToolkit 配置 <pico-software-setup>` 安装头显 APK、确认两只手柄追踪正常。

.. warning::

   启用机械臂前，把急停开关放在触手可及的位置并清空双臂工作空间。确认双臂处于安全起始姿态、线束在全行程内无拉扯，并确保复位路径无障碍物。

启动 RLinf 前，按 `ARX5_beta 说明 <https://github.com/ARXroboticsX/ARX5_beta/blob/main/readme-CN.md>`_ 运行 ``ARX_CAN_doctor``，将左右臂分别映射为 ``can1`` 与 ``can3`` 并拉起两路 CAN 接口。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: 1. 安装与硬件检查

      **安装 RLinf 与 ARX5_beta SDK**\ ：安装 ``arx5`` 运行环境（依赖清单见 ``requirements/embodied/envs/arx5.txt``），单独克隆 `ARXroboticsX/ARX5_beta <https://github.com/ARXroboticsX/ARX5_beta>`_\ （其仓库根目录提供 ``bimanual`` 包），并在每次新开的终端里将其加入 ``PYTHONPATH``：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env arx5 && source .venv/bin/activate
         export PYTHONPATH="/path/to/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"

      **查询稳定的 V4L2 相机路径**\ ，并在 ``examples/embodiment/config/collect_data_dual_arx5.yaml`` 中填写 CAN 接口、三路相机路径以及按视角顺时针旋转角度 ``camera_rotations``\ （``0`` / ``90`` / ``180`` / ``270``）：

      .. code-block:: bash

         ls -l /dev/v4l/by-path/

      .. code-block:: yaml

         left_can_port: can1  # 左臂 CAN 接口
         right_can_port: can3  # 右臂 CAN 接口
         arm_type: 0  # X5-2023 款
         camera_fps: 30  # 三路相机均支持的帧率
         base_camera_serials: ['/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2.4:1.0-video-index0']
         left_camera_serials: ['/dev/v4l/by-path/pci-0000:00:14.0-usb-0:7:1.0-video-index0']
         right_camera_serials: ['/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2.3:1.0-video-index0']
         camera_rotations: {base_0_rgb: 180}

   .. tab-item:: 2. 采集与合并数据集

      **设置目标轨迹数、采集频率与任务描述**\ （编辑 ``examples/embodiment/config/collect_data_dual_arx5.yaml``）：

      .. code-block:: yaml

         runner:
           num_data_episodes: 50
         env:
           eval:
             override_cfg:
               step_frequency: 30
               task_description: Pick and place the objects with both arms.
             data_collection:
               fps: 30

      **启动数据采集**\ （激活 ``.venv`` 且配置好 ``ARX5_beta`` 的 ``PYTHONPATH`` 后，在仓库根目录执行）：

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh collect_data_dual_arx5

      **PICO 手柄按键：** 双臂复位后，按 **B** 开始录制，成功时按 **X** 结束并保存，失败时按 **A** 结束并丢弃。

      **合并分片并导出 MP4 预览**\ （原始分片位于 ``logs/<timestamp>-collect_data_dual_arx5/collected_data/lerobot_dataset/rank_0/id_0/``）：

      .. code-block:: bash

         RUN=$(ls -td logs/*-collect_data_dual_arx5 | head -n 1)

         python -m toolkits.lerobot.merge_lerobot_datasets \
             --source-dir "$RUN/collected_data" \
             --output-dir "$RUN/lerobot_merged"

         python -m toolkits.lerobot.visualize_lerobot_dataset \
             --dataset-path "$RUN/lerobot_merged" \
             --output-dir "$RUN/formatted_samples" \
             --export-mp4 --mp4-fps 30

   .. tab-item:: 3. 训练 OpenPI

      **1. 在 GPU 主机上安装环境**

      在 GPU 主机上克隆仓库并安装 ARX5 的 OpenPI 运行环境（``no_shard`` 推荐 80 GB 显存）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env arx5 --model openpi && source .venv/bin/activate

      **2. 同步合并数据集并计算归一化统计**

      将控制主机上合并后的数据集复制到 GPU 主机（或让 ``ARX5_DATASET`` 指向共享存储），再使用 ``pi05_dualarx5_tcp_rot6d`` 生成 ``norm_stats.json``。将下方命令中的 SSH 用户名、主机 IP 与源路径替换为控制主机的实际信息：

      .. code-block:: bash

         mkdir -p ./arx5-data
         scp -r 'user@192.168.1.20:~/RLinf/logs/arx5_run/lerobot_merged' ./arx5-data/lerobot_merged
         export ARX5_DATASET="$(realpath ./arx5-data/lerobot_merged)"
         python -m toolkits.lerobot.calculate_norm_stats \
             --config-name pi05_dualarx5_tcp_rot6d \
             --repo-id "$ARX5_DATASET"

      **3. 将 π₀.₅ 基座权重转为 FP32**

      下载官方 JAX ``pi05_base`` 权重，并以 ``--action-horizon 20`` 转换为 RLinf OpenPI FP32 格式（FP32 主权重对齐与 EMA 说明见 :doc:`sft_openpi`）：

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
             --input-model ./checkpoints/jax/pi05_base \
             --input-norm-stats "$ARX5_DATASET/norm_stats.json" \
             --output-model ./pi05_base_openpi \
             --output-norm-stats ./pi05_base_openpi/arx5/norm_stats.json \
             --action-dim 32 --action-horizon 20 --max-token-len 200

      **4. 启动 OpenPI SFT**

      在 GPU 主机的仓库根目录启动训练（每 1,000 步保存一次 checkpoint，默认训练至 ``global_step_30000``）：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh realworld_sft_openpi_dual_arx5_tcp_rot6d \
             data.train_data_paths="$ARX5_DATASET" \
             runner.logger.log_path=./logs/arx5_sft \
             actor.model.model_path=./pi05_base_openpi \
             actor.model.openpi_data.norm_stats_path="$ARX5_DATASET/norm_stats.json"

      .. dropdown:: 可选调优（48 GB 显存 / 离散状态输入）

         - **48 GB 显存：** 保持 FP32 主权重，调低 ``actor.micro_batch_size``、开启 ``gradient_checkpointing`` 或多卡启用 ``full_shard``\ （详见 :doc:`sft_openpi`）。
         - **离散状态输入 π₀.₅：** 训练传入 ``actor.model.openpi.discrete_state_input=true``，评估传入 ``rollout.model.openpi.discrete_state_input=true``。

   .. tab-item:: 4. 真机评估

      更新 ``evaluations/realworld/realworld_dual_arx5_openpi_pi05_eval.yaml`` 中的 CAN 接口、V4L2 相机路径，以及标签页 1 中用到的 ``camera_rotations``。启动策略前确认 PICO 追踪正常且急停开关触手可及。该配置默认 ``cluster.num_nodes: 1``，供直连双臂的单台 GPU 工作站直接运行（自动启动 Ray）。

      单机评估需要同时具备标签页 3 的 ``--env arx5 --model openpi`` 环境，并将 ``ARX5_beta`` 加入 ``PYTHONPATH``。如果按标签页 1 与标签页 3 分两台主机部署，先按下方折叠栏启动双节点 Ray 集群，再执行评估命令。

      将 ``ARX5_SFT_CHECKPOINT`` 指向目标 checkpoint（将 ``global_step_30000`` 替换为要评估的步数），保持 ``ARX5_NORM_STATS`` 与 ``ARX5_TASK_DESCRIPTION`` 与训练一致后启动评估：

      .. code-block:: bash

         export ARX5_SFT_CHECKPOINT="$(realpath ./logs/arx5_sft/dual_arx5_tcp_rot6d_openpi_sft/checkpoints/global_step_30000/actor/model_state_dict/full_weights.pt)"
         export ARX5_NORM_STATS="$(realpath ./arx5-data/lerobot_merged/norm_stats.json)"
         export ARX5_TASK_DESCRIPTION="Pick and place the objects with both arms."
         bash evaluations/run_eval.sh realworld_dual_arx5_openpi_pi05_eval

      使用 PICO 手柄按键控制评估：按 **B** 开始回合，按 **X** 记为成功，按 **A** 记为失败。终端输出已打分回合的成功率。按 Ctrl+C 请求停止后，程序会等待双臂回位再退出。

      .. dropdown:: 双节点 Ray 评估（可选）

         若将 GPU 推理（rank 0）与 ARX X5 控制（rank 1）分别部署到两台主机，在评估 YAML 中将 ``cluster.num_nodes`` 改为 2，并将 ``arx5`` 节点组（``node_ranks: 1``）及硬件配置（``node_rank: 1``）改到 rank 1（详见 :doc:`../../guides/realworld_robot`）。

         两台主机激活 ``.venv``，控制主机在启动 Ray 前将 ``ARX5_beta`` 目录加入 ``PYTHONPATH``，再在 GPU 主机启动评估：

         .. code-block:: bash

            # GPU 主机（rank 0，替换为实际 GPU 主机 IP）
            export RLINF_NODE_RANK=0
            ray start --head --port=6379 --node-ip-address=192.168.1.10

            # 控制主机（rank 1，替换为实际 ARX5_beta 路径与主机 IP）
            export PYTHONPATH="$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
            export RLINF_NODE_RANK=1
            ray start --address=192.168.1.10:6379 --node-ip-address=192.168.1.20

         在 GPU 主机执行 ``ray status`` 确认两个节点在线（多网卡配置见 :doc:`../../guides/multi_node`）。

   .. tab-item:: 5. 在线 DAgger

      从已验证的 SFT checkpoint 开始，让模型执行任务，用 PICO 接管并纠正动作，再用成功回合中的人工接管片段训练模型。

      **1. 启动双节点 Ray 集群**

      两台主机使用相同版本的 RLinf，分别按标签页 1 和 3 安装控制主机与 GPU 主机的环境。默认用一张 GPU 同时训练和推理，推荐 80 GB 显存；控制主机连接双臂、相机与 PICO，不需要 GPU。

      .. dropdown:: 两台主机的 Ray 启动命令

         将示例 IP 和 SDK 路径替换为实际值。在 GPU 主机执行：

         .. code-block:: bash

            export RLINF_NODE_RANK=0
            ray start --head --port=6379 --node-ip-address=192.168.1.10

         在控制主机执行：

         .. code-block:: bash

            export PYTHONPATH="$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
            export RLINF_NODE_RANK=1
            ray start --address=192.168.1.10:6379 --node-ip-address=192.168.1.20

      **2. 配置并启动 DAgger**

      在 ``examples/embodiment/config/realworld_dual_arx5_dagger_openpi.yaml`` 中填写 CAN 接口、相机路径和 ``camera_rotations``\ 。checkpoint、归一化统计和任务描述需与 SFT 一致。使用离散状态输入 π₀.₅ 时，设置 ``actor.model.openpi.discrete_state_input=true``\ 。

      在 GPU 主机执行，将示例路径和任务描述替换为对应的 SFT 配置：

      .. code-block:: bash

         export ARX5_SFT_CHECKPOINT="$(realpath ./logs/arx5_sft/dual_arx5_tcp_rot6d_openpi_sft/checkpoints/global_step_30000/actor/model_state_dict/full_weights.pt)"
         export ARX5_NORM_STATS="$(realpath ./arx5-data/lerobot_merged/norm_stats.json)"
         export ARX5_TASK_DESCRIPTION="Pick and place the objects with both arms."
         bash examples/embodiment/run_realworld_async.sh realworld_dual_arx5_dagger_openpi

      **3. 接管纠正与退出**

      双臂复位并完成 PICO 校准后，按 **B** 开始。按住手柄的握持键接管对应机械臂；接管期间，按下扳机键闭合夹爪，松开扳机键打开夹爪。松开握持键后交回模型控制。

      按 **X** 标记成功，按 **A** 标记失败。每个回合结束后，双臂复位并等待再次按 **B**\ 。按 Ctrl+C 停止，等待双臂回位、程序退出。

      .. dropdown:: 持续接管与数据交付

         默认开启持续接管（``env.train.smooth_intervene: true``\ ），需保持 ``runner.enable_decoupled_mode: false``\ 。接管持续到动作块末尾时，会跳过下一次模型推理。左右手切换时，让两个握持键短暂重叠；两手都松开后再次接管，可能需要等待模型返回动作。

         默认只保留成功回合，训练只使用非 padding 帧全部由人工接管的动作窗口。每采集 1,000 动作步交付一轮已完成回合；按 **X** 或等待再次按 **B** 时，数据不一定立即交付。交付可能造成控制停顿。退出前确认需要的回合已保存到 ``online_lerobot``\ ，尚未交付的回合可能丢失。

      .. dropdown:: 训练参数

         .. list-table::
            :header-rows: 1
            :widths: 55 45

            * - 配置项
              - 默认值与含义
            * - ``actor.micro_batch_size`` / ``actor.global_batch_size``
              - 8 / 256；每张 GPU 每个 micro-batch 处理 8 个样本，通过梯度累积和多卡汇总，每次优化器更新共用 256 个样本
            * - ``actor.optim.lr`` / ``actor.optim.lr_warmup_steps``
              - 5e-5 / 80；预热后学习率恒定
            * - ``algorithm.dagger.online_lerobot.min_frames``
              - 达到 2,000 个有效训练样本后开始训练
            * - ``algorithm.dagger.online_lerobot.rolling_lerobot_window_size``
              - 保留最近 30,000 个训练样本
            * - ``runner.weight_sync_interval`` / ``runner.save_interval``
              - 每 20 个训练步同步权重并保存 checkpoint

      启动脚本自动创建 ``logs/<timestamp>-realworld_dual_arx5_dagger_openpi/`` 作为 ``<log_dir>``\ 。若用 ``RLINF_LOG_DIR`` 指定目录，每轮实验需使用不同目录。在 GPU 主机查看：

      - 已收到的回合：``<log_dir>/online_lerobot/``\ 。
      - checkpoint：``<log_dir>/realworld-dual-arx5-dagger-openpi/checkpoints/global_step_<step>/actor/model_state_dict/full_weights.pt``\ 。

结果与常见问题
--------------

合并后的数据集保存在 ``$RUN/lerobot_merged``\ ，逐帧图像、元数据与 MP4 预览保存在 ``$RUN/formatted_samples``\ 。训练前先抽查导出的 MP4 视频，确认相机朝向与示教质量。SFT 与 DAgger 可用 ``tensorboard --logdir ./logs --port 6006`` 查看曲线，指标说明与独立评估选项见 :doc:`../../reference/metrics` 和 :doc:`../../evaluations/guides/realworld`。

DAgger 可查看 ``train/dagger/actor_loss`` 和 ``train/lerobot_dataset/logical_samples``\ ，确认训练进度和有效样本数。

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 处理方法
   * - OpenCV 报错 ``Could not open V4L2 camera``
     - 检查 ``ls -l /dev/video*`` 与 ``id -nG``，执行 ``sudo usermod -aG video "$USER"``，退出并重新登录后在新终端中启动，使 worker 继承 ``video`` 组权限。
   * - 报错找不到 ``bimanual`` 模块
     - 在启动采集或评估前（以及控制主机执行 ``ray start`` 前）导出 ``PYTHONPATH="/path/to/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"``。
   * - 录制画面倒置或侧偏
     - 在 ``collect_data_dual_arx5.yaml`` 中为对应视角设置顺时针 ``camera_rotations``\ （``0`` / ``90`` / ``180`` / ``270``）。
   * - CAN 接口打开失败或机械臂无响应
     - 重新运行 ``ARX5_beta`` 的 ``ARX_CAN_doctor``，确认 ``can1`` 与 ``can3`` 已启动且与配置中的 ``left_can_port`` / ``right_can_port`` 一致。

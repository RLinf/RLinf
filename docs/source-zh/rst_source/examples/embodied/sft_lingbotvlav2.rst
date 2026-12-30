LingbotVLA 2.0 监督微调
========================================

使用 RLinf 从 LingbotVLA 2.0 Foundation Base 起步，在 RoboTwin 与 Robbyant R2 演示数据上做全参数监督微调（SFT）。

概览
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      LingbotVLA 2.0

   .. grid-item-card:: 方法
      :text-align: center

      全参数 SFT

   .. grid-item-card:: 数据
      :text-align: center

      RoboTwin · Robbyant R2 LeRobot

   .. grid-item-card:: 硬件
      :text-align: center

      单机 8 卡（80 GB）

**前置条件：** :doc:`安装说明 </rst_source/start/installation>` · LingbotVLA 2.0 环境（源码位于 ``./.venv/lingbot-vla-v2``）· Foundation Base 与 Qwen3-VL 权重（RoboTwin 蒸馏额外需要 MoGe-2）· RoboTwin HDF5 或 Robbyant R2 LeRobot 演示数据。

安装与运行
---------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: RoboTwin

      **1. 安装环境**

      按 :doc:`安装说明 </rst_source/start/installation>` 和 :doc:`LingbotVLA 2.0 <lingbotvlav2>` 的安装步骤准备并激活 ``lingbotvlav2`` 环境。安装脚本会将上游源码克隆到 ``./.venv/lingbot-vla-v2``，并自动安装 SFT 所需的 LeRobot v3 与 ``utils3d`` 依赖。

      **2. 下载模型**

      下载 Foundation Base、tokenizer 和 MoGe-2 权重：

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b --local-dir ./lingbot-vla-v2-6b
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct
         hf download Ruicheng/moge-2-vitb-normal model.pt --local-dir ./moge-2-vitb-normal

      SFT 从 ``robbyant/lingbot-vla-v2-6b`` 起步；:doc:`PPO 示例 <lingbotvlav2>` 使用独立的 RoboTwin 后训练 checkpoint ``robbyant/lingbot-vla-v2-6b-robotwin``。

      **3. 准备数据**

      下载并解压 `RoboTwin Click Bell 演示数据 <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset/click_bell>`__\ （包含 ``data/episode<i>.hdf5`` 与 ``instructions/episode<i>.json``），转换为 LeRobot v3 格式并生成数据集清单：

      .. code-block:: bash

         hf download TianxingChen/RoboTwin2.0 dataset/click_bell/aloha-agilex_clean_50.zip --repo-type dataset --local-dir ./click_bell
         unzip -q ./click_bell/dataset/click_bell/aloha-agilex_clean_50.zip -d ./click_bell
         PYTHONPATH="$PWD" python toolkits/lerobot/convert_robotwin_to_lerobot.py \
           --raw-root ./click_bell/aloha-agilex_clean_50 \
           --output-root ./robotwin_lerobot/click_bell_clean_50
         printf 'robotwin %s\n' "$PWD/robotwin_lerobot/click_bell_clean_50" > ./robotwin_train.txt

      转换完成后，日志会打印写入的 episode 数和帧数。``robotwin_train.txt`` 每行包含一个机器人名称及对应的 LeRobot 数据集路径。

      **4. 训练**

      从 ``./.venv/lingbot-vla-v2`` 复制上游 RoboTwin 训练配置：

      .. code-block:: bash

         cp ./.venv/lingbot-vla-v2/configs/vla/robotwin/robotwin.yaml ./robotwin.yaml

      在 ``./robotwin.yaml`` 中只修改以下字段，将 teacher 路径替换为第 2 步下载文件的绝对路径：

      .. code-block:: yaml

         train:
           align_params:
             depth:
               moge_path: /path/to/moge-2-vitb-normal/model.pt
               morgbd_path: /path/to/lingbot-vla-v2-6b/depth/model.pt
             video:
               ckpt_path: /path/to/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth
               config_path: /path/to/lingbot-vla-v2-6b/dino_video/config.yaml

      复制后的 ``./robotwin.yaml`` 控制注意力后端、gradient checkpointing 和机器人映射目录；清单中的每一项按机器人名称从该目录加载对应的配置和归一化统计文件。

      在 ``examples/sft/config/robotwin_sft_lingbotvlav2.yaml`` 中填写数据与模型路径：

      .. code-block:: yaml

         data:
           train_data_paths: ./robotwin_train.txt

         actor:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               config_path: ./.venv/lingbot-vla-v2
               training_config_path: ./robotwin.yaml

      使用 Muon 启动单机 8 卡全参数 SFT（每卡 32 个样本，global batch 为 256，共 10,000 次更新）：

      .. code-block:: bash

         rlinf train robotwin_sft_lingbotvlav2

      checkpoint 保存在 ``logs/<timestamp>-robotwin_sft_lingbotvlav2/robotwin_sft_lingbotvlav2/checkpoints/``\ （完整指标与日志后端见 :doc:`训练指标 <../../reference/metrics>`）。

      **5. 评测**

      评测默认使用 2 张 GPU（GPU 0 运行 rollout，GPU 1 运行 RoboTwin）和 2 个并行环境，输出成功率指标 ``eval/success_once``\ （视频保存在 ``logs/<timestamp>-robotwin_click_bell_lingbotvlav2_sft_eval/video/eval/``）。

      在 ``evaluations/robotwin/robotwin_click_bell_lingbotvlav2_sft_eval.yaml`` 中填写权重、资产与模型路径，其中 ``model_path`` 保持指向 Foundation Base（``./lingbot-vla-v2-6b``），``training_config_path`` 指向第 4 步的 ``./robotwin.yaml`` 副本以对齐模型结构：

      .. code-block:: yaml

         runner:
           ckpt_path: ./logs/<timestamp>-robotwin_sft_lingbotvlav2/robotwin_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt

         env:
           eval:
             assets_path: ./RoboTwin

         rollout:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               training_config_path: ./robotwin.yaml
               robot_config_path: ./.venv/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: ./.venv/lingbot-vla-v2/assets/norm_stats/robotwin.json

      导出 ``ROBOTWIN_PATH`` 并启动评测：

      .. code-block:: bash

         export ROBOTWIN_PATH=$PWD/RoboTwin
         rlinf eval robotwin_click_bell_lingbotvlav2_sft_eval

      种子覆盖、placement 与视频录制设置见 :doc:`RoboTwin 评测指南 <../../evaluations/guides/robotwin>`。

      .. dropdown:: 进阶配置（可选）

         - **断点续训**：将 ``runner.resume_dir`` 设为保存的 ``global_step_N`` 目录，保留完整 checkpoint（含 ``actor/data.pt`` 与 ``actor/rng.pt``），并使用相同的 ``./robotwin.yaml`` 和 GPU 卡数（详见 :doc:`断点续训 <../../guides/resume>`）。
         - **注意力后端**：SFT 使用 ``flex_cached`` 一次计算整段序列，PPO 和评测复用前缀 KV 缓存，使用 ``eager``。
         - **后续步骤**：可继续参考 :doc:`LingbotVLA 2.0 强化学习 <lingbotvlav2>` 开展 RL 后训练。

         .. warning::

            如果在 ``./robotwin.yaml`` 中启用 ``data.image_augment``，请从训练开始就将 RLinf 的 ``data.num_workers`` 设为 ``0``，以保证续训可复现。

   .. tab-item:: Robbyant R2

      **1. 安装环境**

      在 GPU 训练节点按 :doc:`安装说明 </rst_source/start/installation>` 和 :doc:`LingbotVLA 2.0 <lingbotvlav2>` 的安装步骤准备并激活 ``lingbotvlav2`` 环境。运行真机闭环评测前，按 :doc:`Robbyant R2 <r2>` 配置机器人控制节点环境。

      **2. 下载模型**

      下载 Foundation Base 与 Qwen3-VL tokenizer 权重：

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b --local-dir ./lingbot-vla-v2-6b
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct

      R2 SFT 配置默认设置 ``actor.model.enable_alignment_heads: false``，直接优化 flow-matching 动作损失，无需下载深度与视频 teacher 权重。

      **3. 准备数据**

      RLinf 内置真机遥操作数据（:doc:`Robbyant R2 <r2>`）与仿真生成的 R2 LeRobot 数据两套字段映射模板。两套模板映射到相同的 14 维双臂相对关节增量与 2 维绝对夹爪通道，仿真数据训练出的 checkpoint 可以直接部署到 R2 真机：

      .. list-table::
         :header-rows: 1
         :widths: 26 42 32

         * - 数据来源
           - 机器人映射模板
           - 映射字段
         * - 真机遥操作数据
           - ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_robot.yaml``
           - 34 维 ``state``、16 维 ``actions``\ （含底盘时取前 16 维）、``image`` 与 ``extra_view_image-{0,1}``
         * - 仿真演示数据
           - ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_sim_robot.yaml``
           - 16 维交错排列 ``state`` / ``actions``、``image`` 与 ``extra_view_image-{0,1}``

      将对应模板复制为 ``./r2_robot_configs/r2.yaml``\ （若数据来自使用 ``observation.state`` 或 ``observation.images.cam_*`` 等自定义列名的外部导出工具，可在 ``./r2_robot_configs/r2.yaml`` 中将 ``origin_keys`` 改为对应列名），按动作 chunk 窗口计算归一化统计量：

      .. code-block:: bash

         mkdir -p ./r2_robot_configs
         cp examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_sim_robot.yaml ./r2_robot_configs/r2.yaml
         PYTHONPATH="$PWD" python toolkits/lerobot/compute_lingbotvlav2_norm_stats.py \
           --dataset-root ./r2_dataset \
           --robot-config ./r2_robot_configs/r2.yaml \
           --output ./r2_robot_configs/r2_norm_stats.json

      把 ``./r2_robot_configs/r2.yaml`` 中的 ``norm_stats`` 改为 ``./r2_robot_configs/r2_norm_stats.json`` 的绝对路径。使用 RLinf 采集的真机遥操作数据时，改为复制 ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_robot.yaml``。

      **4. 训练**

      在 ``examples/sft/config/realworld_r2_sft_lingbotvlav2.yaml``\ （配套 ``examples/embodiment/config/lingbotvlav2/lingbotvlav2_r2_real.yaml``）中填写数据与模型路径：

      .. code-block:: yaml

         data:
           train_data_paths: ./r2_dataset

         actor:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               config_path: ./.venv/lingbot-vla-v2
               robot_config_root: ./r2_robot_configs

      使用 Muon 启动单机 8 卡全参数 SFT（每卡 32 个样本，global batch 为 256，共 10,000 次更新）：

      .. code-block:: bash

         rlinf train realworld_r2_sft_lingbotvlav2

      checkpoint 保存在 ``logs/<timestamp>-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/``。

      **5. 评测**

      使用第 4 步保存的 checkpoint（``logs/<timestamp>-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt``）在未见仿真或真机 LeRobot 轨迹上运行开环轨迹回放，导出 ``MAE(all)``、``MAE(step1)``、逐关节误差（``summary.json``）及轨迹对比图：

      .. code-block:: bash

         CKPT=$(ls -d ./logs/*-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt | tail -n 1)
         PYTHONPATH="$PWD" python toolkits/lerobot/replay_lingbotvlav2.py \
           --dataset ./r2_dataset \
           --ckpt "$CKPT" \
           --model-config examples/embodiment/config/model/lingbotvlav2_r2.yaml \
           --model-path ./lingbot-vla-v2-6b \
           --tokenizer-path ./Qwen3-VL-4B-Instruct \
           --robot-config ./r2_robot_configs/r2.yaml \
           --stats ./r2_robot_configs/r2_norm_stats.json \
           --out ./r2_replay_out \
           --plot

      真机闭环运动前，先在实时观测上运行只读自检（未加 ``--execute`` 时不下发运动指令）：

      .. code-block:: bash

         CKPT=$(ls -d ./logs/*-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt | tail -n 1)
         python -m toolkits.realworld_check.test_r2_lingbotvlav2 \
           --model-path ./lingbot-vla-v2-6b \
           --tokenizer-path ./Qwen3-VL-4B-Instruct \
           --ckpt "$CKPT" \
           --stats ./r2_robot_configs/r2_norm_stats.json \
           --rounds 5

      在 ``evaluations/realworld/realworld_r2_lingbotvlav2_eval.yaml`` 中填写权重、模型与归一化统计文件路径（每次预测 50 步 chunk，返回并执行前 ``rollout.model.num_action_chunks: 30`` 步后重规划，并将单步关节变化限制在 ``policy_max_joint_step: 0.03`` rad 内）：

      .. code-block:: yaml

         runner:
           ckpt_path: ./logs/<timestamp>-realworld_r2_sft_lingbotvlav2/realworld_r2_sft_lingbotvlav2/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt

         rollout:
           model:
             model_path: ./lingbot-vla-v2-6b
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               stats_path: ./r2_robot_configs/r2_norm_stats.json

      启动 R2 真机闭环评测：

      .. code-block:: bash

         export TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas  # 仅 Jetson Thor 需要
         rlinf eval realworld_r2_lingbotvlav2_eval

      .. warning::

         R2 真机闭环评测期间请全程守在物理急停开关旁，并将 ``evaluations/realworld/realworld_r2_lingbotvlav2_eval.yaml`` 中的 ``task_description`` 与 ``reset_joint_qpos`` 对齐数据采集时的初始姿态。

可视化与结果
------------------

运行 ``tensorboard --logdir ./logs --port 6006`` 查看 ``train/l1_loss``\ （动作损失）和 ``train/loss``\ （总损失）。

上述流程以 Click Bell 为例。为与上游 Click Alarmclock 参考结果对比，RLinf 使用相同训练入口与配置在 Alarmclock 清单上训练了 10,000 次更新（8 张 GPU、每卡 32 个样本、global batch 为 256、seed 42、Muon）。下表统计第 9,001–10,000 次更新的平均损失。

.. list-table:: 最后 1,000 次更新的平均损失
   :header-rows: 1
   :widths: 50 25 25

   * - 运行版本
     - 动作损失
     - 总损失
   * - RLinf
     - 0.005918
     - 0.007775
   * - 上游参考结果
     - 0.006710
     - 0.008571

.. figure:: https://raw.githubusercontent.com/RLinf/misc/6301b36457b63ca53effcd661a4cb386df9eacb7/pic/lingbotvlav2_sft_alarmclock_10000_007dffe.png
   :align: center
   :width: 100%
   :alt: Click Alarmclock 10,000 次更新的动作损失与总损失，对比 RLinf 与上游参考结果。

   Click Alarmclock 动作损失（上）与总损失（下）。实线为最近 100 次更新的滑动均值，浅蓝色曲线为 RLinf 逐次更新的原始损失。纵轴范围为 0–0.15，早期超过 0.15 的数值不在图内显示。

在 1,000 条 Robbyant R2 魔方 ``twist_top`` 演示数据（覆盖 8 类双臂指令，划分为 904 条训练轨迹与 96 条未见验证轨迹，8 × A800 80 GB GPU，global batch 为 256，训练 10,000 次更新，约 6.2–6.5 s/step）上，第 10,000 步 checkpoint 的 50 步开环轨迹回放误差如下：

.. list-table:: Robbyant R2 SFT 与开环轨迹回放（第 10,000 步）
   :header-rows: 1
   :widths: 40 20 20 20

   * - 数据集划分
     - 轨迹数
     - ``MAE(all)`` (rad)
     - ``MAE(step1)`` (rad)
   * - 训练集均衡抽样（每类任务 4 条）
     - 32
     - 0.0124
     - 0.0124
   * - 未见验证集（每类任务 12 条）
     - 96
     - 0.0142
     - 0.0126

离线损失与开环回放指标用于检验优化收敛和轨迹跟踪精度，闭环任务成功率需按第 5 步执行闭环评测。

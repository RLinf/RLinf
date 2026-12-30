RMBench π₀.₅ Short Memory 微调
==============================

使用公开的 Aloha 演示数据微调 RoboTwin π₀.₅ checkpoint，并在 `RMBench <https://rmbench.github.io/>`__ 模拟器中评测。RMBench 考察 policy 能否利用历史观测完成任务，例如在物体被遮挡后仍记住它的位置。

概览
----

policy 根据头部与双腕相机的 8 帧历史 RGB 图像、本体关节状态以及语言指令，预测 32 步双臂关节和夹爪目标位置。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      带 Short Memory 的 π₀.₅

   .. grid-item-card:: 算法
      :text-align: center

      SFT

   .. grid-item-card:: 任务
      :text-align: center

      Aloha ``demo_clean``

   .. grid-item-card:: 硬件
      :text-align: center

      NVIDIA GPU

| **你将完成：** 安装依赖 → 转换演示数据 → 下载基座权重 → 启动 SFT → 查看 ``train/loss``。
| **前置条件：** :doc:`环境安装 </rst_source/start/installation>` · NVIDIA GPU（默认 SFT batch 配置使用 8 × 80 GB GPU）。

任务
~~~~

公开的 ``demo_clean`` 数据集覆盖 10 个任务、共 500 条演示（每个任务 50 个 episode），默认划分为 450 个训练 episode（298,032 帧）与 50 个验证 episode（32,509 帧）。

.. dropdown:: 包含的 10 个任务

   .. code-block:: text

      battery_try          blocks_ranking_try   cover_blocks
      observe_and_pickup   place_block_mat      press_button
      put_back_block       rearrange_blocks     swap_T
      swap_blocks

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 字段
     - 说明
   * - 观测
     - 头部和双腕相机的 RGB 图像、当前关节和夹爪位置，以及语言指令。
   * - 历史
     - 原始数据为 15 Hz；每个相机每隔 53 步取一帧，共取 8 帧（含当前帧），覆盖约 24.7 秒。
   * - 动作
     - 每次预测 32 步的 14 维 Aloha action chunk（双臂各 6 个关节和 1 个夹爪）；训练使用关节增量和绝对夹爪位置。

Short Memory 如何使用历史帧见 :doc:`Short Memory <pi0/short_memory>`。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: NVIDIA CUDA
      :sync: cuda

      **1. 安装**

      克隆 RLinf 并进入仓库根目录，安装并激活 ``.venv`` 中的 OpenPI 训练与数据环境，然后检出固定版本的 RMBench 仓库：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env rmbench && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RMBench.git
         git -C RMBench checkout 7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7

      **2. 准备演示数据**

      下载指定版本的 `RMBench 演示数据 <https://huggingface.co/datasets/TianxingChen/RMBench/tree/5d8ff21038fba32ea549e9eee8497aaba9aab5cf>`__\ ，并将 HDF5 episode 转换为 LeRobot v2.1 格式（按任务划分训练集与验证集，仅用训练集计算 ``rmbench_lerobot/norm_stats.json``\ ）：

      .. code-block:: bash

         bash RMBench/scripts/_download_data.sh --revision 5d8ff21038fba32ea549e9eee8497aaba9aab5cf
         python -m toolkits.rmbench.prepare_data \
           --dataset-root RMBench/data/demo_clean \
           --output-dir rmbench_lerobot

      默认每任务留 5 条验证集时的预期输出：

      .. code-block:: text

         train: 450 episodes, 298032 frames
         val: 50 episodes, 32509 frames
         Saved the LeRobot datasets and OpenPI norm_stats.json in rmbench_lerobot

      图像直接写入 ``rmbench_lerobot/train`` 和 ``rmbench_lerobot/val`` 下的 Parquet 文件，请预留数十 GB 可用磁盘空间。若将全部 500 条演示都用于训练，可追加 ``--val-episodes-per-task 0``。

      **3. 下载模型**

      下载起始权重 `RoboTwin π₀.₅ <https://huggingface.co/motus-robotics/pi0.5_robotwin2/tree/effc6e1a99bd4d0edf9447e8ba313def67649cfe>`__\ ：

      .. code-block:: bash

         hf download motus-robotics/pi0.5_robotwin2 model.safetensors \
           --revision effc6e1a99bd4d0edf9447e8ba313def67649cfe --local-dir ./checkpoints/rmbench_base

      **4. 启动训练**

      使用默认配置（``examples/sft/config/rmbench_sft_openpi_pi05.yaml``\ ）以 global batch size 128 全参数微调 11,642 步（约 5 个 epoch）：

      .. code-block:: bash

         rlinf train rmbench_sft_openpi_pi05 \
           data.train_data_paths="$PWD/rmbench_lerobot/train" \
           actor.model.model_path="$PWD/checkpoints/rmbench_base" \
           actor.model.openpi_data.norm_stats_path="$PWD/rmbench_lerobot/norm_stats.json"

      .. dropdown:: 调整 GPU 数量与当前帧对照（可选）

         - **更改卡数：** 默认在 8 卡上使用 micro-batch size 8（global batch size 128）。增减 GPU 数量时同步调整 ``actor.micro_batch_size``\ ，保证 128 能被卡数与每卡 batch size 的乘积整除。
         - **仅用当前帧 SFT（关闭 Short Memory）：** 在启动命令末尾追加 ``actor.model.openpi.short_memory=false``。

可视化与结果
------------

运行 ``tensorboard --logdir ./logs --port 6006`` 查看 ``train/loss``\ ，指标定义与 Weights & Biases / SwanLab 配置见 :doc:`训练指标 </rst_source/reference/metrics>`。正常训练时 ``train/loss`` 会在 11,642 步内平稳下降。

训练每 2,329 步保存一次 checkpoint（最终为 ``global_step_11642``\ ），位于 ``logs/<timestamp>-rmbench_sft_openpi_pi05/rmbench_pi05_short_memory_sft/checkpoints/global_step_<N>/``。评测时将该目录与 ``rmbench_lerobot/norm_stats.json`` 传入 :doc:`RMBench 评测指南 <../../evaluations/guides/rmbench>`\ ，按指南搭建独立模拟器环境并统计闭环成功率 ``eval/success_once``\ （默认任务为 ``observe_and_pickup``\ ）。

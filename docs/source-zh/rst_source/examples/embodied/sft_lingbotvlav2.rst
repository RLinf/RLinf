LingbotVLA 2.0 监督微调
========================================

使用 RLinf 从 LingbotVLA 2.0 Foundation Base 起步，在 RoboTwin 上做全参数监督微调（SFT）。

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

      RoboTwin 多数据集清单

   .. grid-item-card:: 硬件
      :text-align: center

      单机 8 卡（80 GB）

**前置条件：** :doc:`安装说明 </rst_source/start/installation>` · LingbotVLA 2.0 环境（源码位于 ``./.venv/lingbot-vla-v2``）· Foundation Base、Qwen3-VL 与 MoGe-2 权重 · RoboTwin HDF5 演示数据 · 第 5 步评测所需的 RoboTwin 仓库与场景资产。

任务
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 26 28 22

   * - 环境
     - 任务 / 套件
     - 配置 / 权重
     - 训练目标
   * - RoboTwin
     - Click Bell
     - ``robotwin_sft_lingbotvlav2``
     - 从 Foundation Base 起步，使用深度和视频 teacher 微调。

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
           enable_gradient_checkpointing: true
           align_params:
             use_future_video: true
             depth:
               model_type: MoRGBD
               use_future_depth: true
               moge_path: /path/to/moge-2-vitb-normal/model.pt
               morgbd_path: /path/to/lingbot-vla-v2-6b/depth/model.pt
             video:
               ckpt_path: /path/to/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth
               config_path: /path/to/lingbot-vla-v2-6b/dino_video/config.yaml

      复制后的 ``./robotwin.yaml`` 控制注意力后端、gradient checkpointing 和机器人映射目录；清单中的每一项按机器人名称从该目录加载对应的配置和归一化统计文件。

      使用 Muon 启动单机 8 卡全参数 SFT（每卡 32 个样本，global batch 为 256，共 10,000 次更新）：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robotwin_sft_lingbotvlav2 \
           actor.model.model_path=./lingbot-vla-v2-6b \
           actor.model.tokenizer_path=./Qwen3-VL-4B-Instruct \
           actor.model.lingbotvlav2.training_config_path=./robotwin.yaml \
           data.train_data_paths=./robotwin_train.txt \
           runner.logger.log_path=./logs/lingbotvlav2-sft

      checkpoint 保存在 ``./logs/lingbotvlav2-sft/robotwin_sft_lingbotvlav2/checkpoints/``。运行 ``tensorboard --logdir ./logs --port 6006`` 查看 ``train/loss`` 与 ``train/l1_loss``\ （完整指标见 :doc:`训练指标 <../../reference/metrics>`）。

      **5. 评测**

      评测默认使用 2 张 GPU（GPU 0 运行 rollout，GPU 1 运行 RoboTwin）和 2 个并行环境，输出成功率指标 ``eval/success_once``\ （视频保存在 ``../results/video/eval``）。

      将 ``rollout.model.model_path`` 保持指向 Foundation Base（``./lingbot-vla-v2-6b``），``training_config_path`` 指向第 4 步的 ``./robotwin.yaml`` 副本以对齐模型结构，再通过 ``runner.ckpt_path`` 加载训练得到的权重：

      .. code-block:: bash

         export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$PWD/RoboTwin}"
         export ROBOTWIN_ASSETS_PATH="$ROBOTWIN_PATH"
         export SFT_CHECKPOINT_DIR="$PWD/logs/lingbotvlav2-sft/robotwin_sft_lingbotvlav2/checkpoints/global_step_10000"
         bash evaluations/run_eval.sh robotwin robotwin_click_bell_lingbotvlav2_sft_eval \
           runner.ckpt_path="${SFT_CHECKPOINT_DIR}/actor/model_state_dict/full_weights.pt" \
           rollout.model.model_path=./lingbot-vla-v2-6b \
           rollout.model.tokenizer_path=./Qwen3-VL-4B-Instruct \
           rollout.model.lingbotvlav2.training_config_path=./robotwin.yaml

      种子覆盖、placement 与视频录制设置见 :doc:`RoboTwin 评测指南 <../../evaluations/guides/robotwin>`。

      .. dropdown:: 进阶配置（可选）

         - **断点续训**：将 ``runner.resume_dir`` 设为保存的 ``global_step_N`` 目录，保留完整 checkpoint（含 ``actor/data.pt`` 与 ``actor/rng.pt``），并使用相同的 ``./robotwin.yaml`` 和 GPU 卡数（详见 :doc:`断点续训 <../../guides/resume>`）。
         - **注意力后端**：SFT 使用 ``flex_cached`` 一次计算整段序列，PPO 和评测复用前缀 KV 缓存，使用 ``eager``。
         - **后续步骤**：可继续参考 :doc:`LingbotVLA 2.0 强化学习 <lingbotvlav2>` 开展 RL 后训练。

         .. warning::

            如果在 ``./robotwin.yaml`` 中启用 ``data.image_augment``，请从训练开始就将 RLinf 的 ``data.num_workers=0``，以保证续训可复现。

可视化与结果
------------------

运行 ``tensorboard --logdir ./logs --port 6006`` 查看 ``train/l1_loss``\ （动作损失）和 ``train/loss``\ （总损失）。

上述默认流程使用 Click Bell。为与已有 Click Alarmclock 参考结果对比，``007dffe`` 版本沿用相同训练入口与配方，将数据清单换为 Alarmclock：8 张 GPU、每卡 32 个样本、global batch 256、seed 42、Muon，共 10,000 次更新。训练在第 100 次更新保存 checkpoint，再恢复至总计 10,000 次更新，scheduler 全程按 10,000 次更新配置。运行退出码为 0，10,000 次更新的动作损失与总损失均为有限值。

下表统计第 9,001–10,000 次更新的均值。参考曲线来自此前运行，本次 RLinf 曲线收敛后的训练损失更低。与 RLinf 参考曲线逐次更新比较，动作损失 MAE 为 0.002289，总损失 MAE 为 0.002297。

.. list-table:: 最后 1,000 次更新的平均损失
   :header-rows: 1
   :widths: 50 25 25

   * - 运行版本
     - 动作损失
     - 总损失
   * - RLinf（``007dffe``\ ）
     - 0.005918
     - 0.007775
   * - RLinf 参考结果
     - 0.006748
     - 0.008609
   * - 上游参考结果
     - 0.006710
     - 0.008571

.. figure:: https://raw.githubusercontent.com/RLinf/misc/6301b36457b63ca53effcd661a4cb386df9eacb7/pic/lingbotvlav2_sft_alarmclock_10000_007dffe.png
   :align: center
   :width: 100%
   :alt: Click Alarmclock 10,000 次更新的动作损失与总损失，对比 007dffe 版本和已有 RLinf、上游参考结果。

   Click Alarmclock 动作损失（上）与总损失（下）。各条曲线为最近 100 次更新的滑动均值，浅蓝色曲线为本次 RLinf 逐次更新的原始损失。纵轴范围为 0–0.15，早期超过 0.15 的数值不在图内显示。

训练曲线用于观察优化过程，闭环任务成功率需按第 5 步使用对应任务评测。

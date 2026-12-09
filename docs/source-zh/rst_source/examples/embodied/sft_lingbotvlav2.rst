LingbotVLA 2.0 监督微调
========================================

使用 RLinf 从 LingbotVLA 2.0 Foundation Base 开始，在 RoboTwin 上做全参数 SFT。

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

      RoboTwin multi-dataset 清单

   .. grid-item-card:: 硬件
      :text-align: center

      单机 8 卡

| **前置条件：** :doc:`安装说明 </rst_source/start/installation>` · LingbotVLA 2.0 环境 · Foundation Base、Qwen3-VL 与 MoGe-2 权重 · RoboTwin HDF5 数据集（见下文步骤）。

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

      按 :doc:`安装说明 </rst_source/start/installation>` 和 :doc:`LingbotVLA 2.0 <lingbotvlav2>` 的步骤安装并激活 ``lingbotvlav2`` 虚拟环境。安装脚本已包含 SFT 所需的 LeRobot v3 与 ``utils3d`` 依赖。

      **2. 下载模型**

      下载 Foundation Base、tokenizer 和 MoGe-2 权重。

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b --local-dir ./lingbot-vla-v2-6b
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct
         hf download Ruicheng/moge-2-vitb-normal model.pt --local-dir ./moge-2-vitb-normal

      SFT 从 ``robbyant/lingbot-vla-v2-6b`` 开始训练。:doc:`PPO 示例 <lingbotvlav2>` 使用独立的 RoboTwin 后训练 checkpoint ``robbyant/lingbot-vla-v2-6b-robotwin``。

      **3. 准备数据**

      从 `RoboTwin Click Bell 数据集发布页 <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset/click_bell>`__ 下载 ``aloha-agilex_clean_50.zip``，解压到 ``./click_bell``。解压后的数据集包含 ``data/episode<i>.hdf5`` 和 ``instructions/episode<i>.json``。

      .. code-block:: bash

         PYTHONPATH="$PWD" python toolkits/lerobot/convert_robotwin_to_lerobot.py \
           --raw-root ./click_bell/aloha-agilex_clean_50 \
           --output-root ./robotwin_lerobot/click_bell_clean_50

      转换完成后，日志会显示写入的 episode 数和帧数。创建 ``robotwin_train.txt``，每行写一个 ``robot_name dataset_path``：

      .. code-block:: text

         robotwin /path/to/robotwin_lerobot/click_bell_clean_50

      **4. 训练**

      从第 1 步安装的源码目录复制 ``configs/vla/robotwin/robotwin.yaml``，在副本中只修改下面列出的配置项。将示例中的 teacher 路径换成第 2 步下载的文件的绝对路径。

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

      在 ``examples/sft/config/robotwin_sft_lingbotvlav2.yaml`` 中填写以下路径。将 ``config_path`` 设为第 1 步的源码目录，``training_config_path`` 指向修改后的 ``robotwin.yaml`` 副本。

      .. code-block:: yaml

         actor:
           model:
             model_path: /path/to/lingbot-vla-v2-6b
             tokenizer_path: /path/to/Qwen3-VL-4B-Instruct
             lingbotvlav2:
               config_path: /path/to/lingbot-vla-v2
               training_config_path: /path/to/your/robotwin.yaml
         data:
           train_data_paths: /path/to/robotwin_train.txt

      训练配置控制 attention 后端、gradient checkpointing 和机器人映射目录。清单中的每一项按机器人名称从该目录加载对应的 YAML 和归一化统计文件。

      示例使用 Muon，在单机 8 卡上训练，每卡 32 个样本，global batch 为 256，学习率按 10,000 次更新调度。

      运行 SFT：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robotwin_sft_lingbotvlav2

      日志保存在 ``logs/<timestamp>-robotwin_sft_lingbotvlav2/``，checkpoint 保存在其中的 ``robotwin_sft_lingbotvlav2/checkpoints/`` 子目录。训练时可在 TensorBoard 中查看 ``train/l1_loss``，完整指标见 :doc:`训练指标 <../../reference/metrics>`。

      续训时，将 ``runner.resume_dir`` 设为保存的 ``global_step_N`` 目录。保留完整 checkpoint，包括 ``actor/data.pt`` 和 ``actor/rng.pt``，并使用相同的训练配置和卡数。

      如果在训练配置中启用 ``data.image_augment``，请从训练开始就将 RLinf 的 ``data.num_workers`` 设为 0，以便续训。

      **5. 评测**

      默认用第 0 张 GPU 运行 rollout，第 1 张 GPU 运行 RoboTwin。如果 RoboTwin 位于 RLinf 仓库外，将 ``ROBOTWIN_PATH`` 设为已有的源码目录。在 ``evaluations/robotwin/robotwin_click_bell_lingbotvlav2_sft_eval.yaml`` 的 ``rollout.model`` 中填写模型、tokenizer、机器人映射、归一化统计文件路径，并将 ``training_config_path`` 指向第 4 步修改后的 ``robotwin.yaml`` 副本，使对齐头结构与 SFT checkpoint 一致。

      将 ``SFT_CHECKPOINT_DIR`` 设为 ``global_step_N`` 目录的绝对路径，并传入 RLinf 保存的完整权重文件：

      .. code-block:: bash

         export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$PWD/RoboTwin}"
         export ROBOTWIN_ASSETS_PATH="$ROBOTWIN_PATH"
         bash evaluations/run_eval.sh robotwin robotwin_click_bell_lingbotvlav2_sft_eval \
           runner.ckpt_path="${SFT_CHECKPOINT_DIR}/actor/model_state_dict/full_weights.pt"

      .. dropdown:: 注意力后端说明

         SFT 使用 ``flex_cached`` 一次计算整段序列；评测解码时复用前缀 KV 缓存，key 序列比 query 序列长，因此使用 ``eager``\ 。上游 RoboTwin 流程也在 `训练配置 <https://github.com/robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/configs/vla/robotwin/robotwin.yaml#L36>`__ 和 `部署代码 <https://github.com/robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/deploy/lingbot_vla_v2_policy.py#L289-L290>`__ 中保持同样设置。

可视化与结果
------------------

在 Click Alarmclock 单任务对照实验中，上游 LingbotVLA 2.0 与 RLinf 各完成 10,000 步全参数 SFT，global batch 均为 256。两条 action loss 的逐步平均绝对差为 0.000293；最后 1,000 步的平均 action loss 分别为上游 0.006710、RLinf 0.006748。

`查看 10,000 步的 action loss 和总 loss 曲线 <https://github.com/user-attachments/assets/9bd526bf-bf38-4d35-a573-1f63d34b652f>`__\ 。

使用同一上游评测器在 CUDA 上离线回放两份第 10,000 步 checkpoint，覆盖 RoboTwin 的 4 条已录制轨迹。399 个有效帧上的两侧动作 MAE 为 0.00451。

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

      按 :doc:`安装说明 </rst_source/start/installation>` 和 :doc:`LingbotVLA 2.0 <lingbotvlav2>` 的步骤安装并激活虚拟环境，然后在 RLinf 仓库根目录安装深度 teacher 的额外依赖。

      .. code-block:: bash

         uv pip install "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"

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

      LingBot-VLA V2 的 SFT 入口使用 Official 配方（``actor.model.trainability_source: official``）。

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
               robot_config_path: /path/to/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: /path/to/lingbot-vla-v2/assets/norm_stats/robotwin.json
         data:
           train_data_paths: /path/to/robotwin_train.txt

      训练使用上游配方指定的 attention 后端和机器人映射目录。

      清单按机器人名称从该目录读取 YAML。将 ``robot_config_path`` 设为待评测机器人在训练中使用的 YAML。``stats_path`` 填写该 YAML 中 ``norm_stats`` 指向的文件。``norm_stats`` 的相对路径从 LingBot-VLA V2 源码目录解析。

      示例使用 Muon，在单机 8 卡上训练，每卡 32 个样本，global batch 为 256，学习率按 10,000 次更新调度。

      运行 SFT：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh robotwin_sft_lingbotvlav2

      日志保存在 ``logs/<timestamp>-robotwin_sft_lingbotvlav2/``，checkpoint 保存在其中的 ``robotwin_sft_lingbotvlav2/checkpoints/`` 子目录。训练时可在 TensorBoard 中查看 ``train/l1_loss``，完整指标见 :doc:`训练指标 <../../reference/metrics>`。

      续训时，将 ``runner.resume_dir`` 设为保存的 ``global_step_N`` 目录。保留完整 checkpoint，包括 ``actor/data.pt`` 和 ``actor/rng.pt``，并使用相同的训练配置和卡数。

      如果在上游配方启用 ``data.image_augment``，请从训练开始就将 RLinf 的 ``data.num_workers`` 设为 0，以便续训。

      **5. 评测**

      SFT 使用 ``flex_cached`` 一次计算整段序列。评测解码时复用前缀 KV 缓存，key 序列比 query 序列长。当前 ``flex_cached`` 的掩码要求两者等长，因此评测使用 ``eager``\ 。

      上游 RoboTwin 流程也分别在 `SFT 配方 <https://github.com/robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/configs/vla/robotwin/robotwin.yaml#L36>`__ 和 `部署代码 <https://github.com/robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/deploy/lingbot_vla_v2_policy.py#L289-L290>`__ 中使用这两个后端。

      默认用第 0 张 GPU 运行 rollout，第 1 张 GPU 运行 RoboTwin。如果 RoboTwin 位于 RLinf 仓库外，将 ``ROBOTWIN_PATH`` 设为已有的源码目录。将训练用的模型路径填入 ``evaluations/robotwin/robotwin_click_bell_lingbotvlav2_sft_eval.yaml`` 的 ``rollout.model``。

      加载 SFT checkpoint 时保留对齐头。将 ``SFT_CHECKPOINT_DIR`` 设为 ``global_step_N`` 目录的绝对路径，并传入 RLinf 保存的完整权重文件。

      .. code-block:: bash

         export ROBOTWIN_PATH="${ROBOTWIN_PATH:-$PWD/RoboTwin}"
         export ROBOTWIN_ASSETS_PATH="$ROBOTWIN_PATH"
         bash evaluations/run_eval.sh robotwin robotwin_click_bell_lingbotvlav2_sft_eval \
           runner.ckpt_path="${SFT_CHECKPOINT_DIR}/actor/model_state_dict/full_weights.pt"

可视化与结果
------------------

Click Alarmclock 单任务对照使用 RLinf 的 rev05 实验版。Official 和 RLinf 各完成 10,000 步全参数 SFT，global batch 均为 256。两条 action loss 的逐步平均绝对差为 0.000293。最后 1,000 步的平均 action loss 分别为 Official 0.006710、RLinf 0.006748。

`查看 10,000 步的 action loss 和总 loss 曲线 <https://github.com/user-attachments/assets/9bd526bf-bf38-4d35-a573-1f63d34b652f>`__\ 。

使用同一 Official evaluator 在 CUDA 上离线回放两份第 10,000 步 checkpoint，覆盖 RoboTwin 的 4 条已录制轨迹。399 个有效帧上的两侧动作 MAE 为 0.00451。

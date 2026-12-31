LingbotVLA 2.0 强化学习
=======================

.. figure:: https://raw.githubusercontent.com/robbyant/lingbot-vla-v2/ecca77bb259b9592d5fc0eb2b4972d4a236ed2c8/assets/lingbot_vla2_framework.png
   :align: center
   :width: 90%

   LingbotVLA 2.0 框架（图片来源：`Robbyant <https://github.com/robbyant/lingbot-vla-v2>`__）。

用 PPO 或 GRPO 在 RoboTwin 2.0 上微调 `LingbotVLA 2.0 <https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin>`__ 的动作专家。RLinf **原生**\ 加载官方发布的 RoboTwin checkpoint，并以它作为训练起点。LingbotVLA 2.0 是基于 Qwen3-VL 底座的视觉-语言-动作模型：它的混合专家（MoE）动作专家通过 flow matching 在 55 维的 latent 动作空间中生成 50 步动作块，再由机器人配置映射为 RoboTwin 的 14 维关节指令。两种算法都只更新动作专家，Qwen3-VL 底座和动作专家的 MoE 路由器保持冻结。

从 Foundation Base 开始监督微调，请参阅 :doc:`LingbotVLA 2.0 SFT <sft_lingbotvlav2>`。

概览
----------------------------------------

在 RoboTwin 2.0 上训练 LingbotVLA 2.0 时，``click_bell`` 任务可选 PPO 或 GRPO，``hanging_mug`` 任务使用 GRPO。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 环境
      :text-align: center

      RoboTwin 2.0

   .. grid-item-card:: 算法
      :text-align: center

      PPO / GRPO

   .. grid-item-card:: 任务
      :text-align: center

      Click Bell · Hanging Mug

   .. grid-item-card:: 硬件
      :text-align: center

      1 节点 · 4 GPU（48 GB）

| **你将完成：** 原生安装 → 克隆 RoboTwin 与资产 → 下载检查点 → 填写模型路径 → PPO / GRPO → 观察 ``env/success_once``。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · RoboTwin 仓库与资产 · LingbotVLA 2.0 与 Qwen3-VL 检查点（见下文步骤）。

任务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 30 24

   * - 环境
     - 任务 / 套件
     - 配置 / 权重
     - 重点
   * - RoboTwin
     - Click Bell
     - ``robotwin_click_bell_ppo_lingbotvlav2``
     - 从官方 RoboTwin checkpoint 出发，用 PPO 训练动作专家。
   * - RoboTwin
     - Click Bell
     - ``robotwin_click_bell_grpo_lingbotvlav2``
     - 每组采样 8 条轨迹，使用 GRPO 训练动作专家，无需价值头。
   * - RoboTwin
     - Hanging Mug
     - ``robotwin_hanging_mug_grpo_lingbotvlav2``
     - GRPO 训练使用随机种子，每条轨迹最多 900 步。

观测与动作
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38

   * - 字段
     - 说明
   * - Observation
     - 头部相机、左右腕部相机，以及 14 维关节状态。
   * - Action
     - 每步 14 维关节指令，由 50 步、每步 55 维的 latent 动作块解码得到。
   * - Reward
     - RoboTwin 任务成功信号。
   * - Prompt
     - RoboTwin episode 的自然语言任务指令。

安装与运行
----------

.. include:: _setup_common.rst

LingbotVLA 1.0 与 2.0 安装的 Python 包都叫 ``lingbotvla``，需要各自使用独立的虚拟环境。安装脚本默认将 `RLinf 维护的 LingbotVLA 2.0 fork <https://github.com/RLinf/lingbot-vla-v2/tree/rlinf>`__ 的 ``rlinf`` 分支克隆到 ``.venv/lingbot-vla-v2``；如需其他位置，在安装前设置 ``LINGBOT_VLA_V2_PATH``。

.. tab-set::

   .. tab-item:: RoboTwin

      **1. 安装环境**

      安装 LingbotVLA 2.0 环境、克隆 RoboTwin 仓库并下载资产：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model lingbotvlav2 --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support
         (cd RoboTwin && bash script/_download_assets.sh)

      **2. 下载资源与模型**

      下载 LingbotVLA 2.0 的 RoboTwin checkpoint 与 Qwen3-VL 底座模型：

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b-robotwin --local-dir ./lingbot-vla-v2-6b-robotwin
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct

      **3. 启动训练**

      LingbotVLA 2.0 配置文件一览：

      .. list-table::
         :header-rows: 1
         :widths: 32 68

         * - 用途
           - 配置文件
         * - PPO（Click Bell）
           - ``examples/embodiment/config/robotwin_click_bell_ppo_lingbotvlav2.yaml``
         * - GRPO（Click Bell）
           - ``examples/embodiment/config/robotwin_click_bell_grpo_lingbotvlav2.yaml``
         * - GRPO（Hanging Mug）
           - ``examples/embodiment/config/robotwin_hanging_mug_grpo_lingbotvlav2.yaml``
         * - 模型默认配置（与评测共用）
           - ``examples/embodiment/config/model/lingbotvlav2.yaml``

      在 PPO 或 GRPO 实验配置中填写模型路径与 RoboTwin 资产目录：

      .. code-block:: yaml

         env:
           train:
             assets_path: ./RoboTwin
           eval:
             assets_path: ./RoboTwin

         actor:
           model:
             model_path: ./lingbot-vla-v2-6b-robotwin/checkpoints/global_step_50000/hf_ckpt
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               training_config_path: ./lingbot-vla-v2-6b-robotwin/lingbotvla_cli.yaml
               robot_config_path: ./.venv/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: ./.venv/lingbot-vla-v2/assets/norm_stats/robotwin.json

      导出 RoboTwin 路径后启动 PPO 训练：

      .. code-block:: bash

         export ROBOTWIN_PATH=$PWD/RoboTwin
         rlinf train robotwin_click_bell_ppo_lingbotvlav2

      GRPO 训练使用相同的 YAML 修改，然后运行：

      .. code-block:: bash

         rlinf train robotwin_click_bell_grpo_lingbotvlav2

      在 Hanging Mug 的 GRPO 配置中填入相同的路径。每条轨迹最多 900 步（``max_episode_steps: 900``）。每个训练步用 64 个环境（``total_num_envs: 64``）采样 4 轮（``rollout_epoch: 4``），共收集 256 条轨迹。

      actor 的优化器每次更新使用的全局批次包含 256 个动作块样本（``actor.global_batch_size: 256``）。

      RLinf 为 22 个 RoboTwin 任务提供了种子列表，其中不含 ``hanging_mug``，因此该配置将 ``seeds_path`` 设为 ``null`` 以使用随机种子。

      .. code-block:: bash

         rlinf train robotwin_hanging_mug_grpo_lingbotvlav2

      .. dropdown:: 进阶配置（可选）

         - **断点续训**：在训练配置中将 ``runner.resume_dir`` 设为已保存的 checkpoint 目录。
         - **注意力后端**：PPO rollout 和评测复用前缀 KV 缓存，key 序列比 query 序列长，因此使用 ``eager``。:doc:`SFT 示例 <sft_lingbotvlav2>` 使用 ``flex_cached`` 计算整段序列。
         - **Flow-SDE PPO 与价值头预热**：rollout 在每个动作块中随机选一个去噪步按 flow-SDE 采样，其余步沿 ODE 推进。PPO 对该步解码出的 14 个 latent 坐标以 ``logprob_type: token_level`` 和 ``clip_ratio_c: 3.0`` 计算更新，配合 chunk 级奖励与 ``actor.optim.critic_warmup_steps: 20``。
         - **混合精度**：actor 以 ``fp32`` 保存可训练的动作专家权重以避免小学习率更新被舍入，FSDP2 仍以 ``bf16`` 计算，rollout 保留 ``bf16`` 权重副本。
         - **梯度检查点**：配置默认开启 ``actor.fsdp_config.gradient_checkpointing``\ ，以降低 fp32 6B actor 的激活显存占用；显存充足时可设为 ``false``\ ，以显存换吞吐。
         - **log-prob 漂移保护**：每次更新前 actor 重新计算每个采样 SDE 步的概率。若样本在 rollout 与 actor 间的总 log-probability 差值超过 ``algorithm.max_recompute_logprob_gap: 1.0e-3``，训练停止；最大差值记录在 ``actor/rollout_train_joint_logprob_gap_max``。
         - **独立评测 Click Bell**：评测 PPO 或 GRPO checkpoint 时，请参阅 :doc:`RoboTwin 评测指南 <../../evaluations/guides/robotwin>` 中的 LingbotVLA 2.0 标签页。

可视化与结果
----------------------------------------

执行 ``tensorboard --logdir ./logs --port 6006`` 启动 TensorBoard，关注任务成功率指标 ``env/success_once``。传入 ``env.eval.video_cfg.save_video=True`` 可保存评估视频，完整指标与日志后端说明见 :doc:`训练指标 <../../reference/metrics>`。

训练曲线
~~~~~~~~~~~~

在 RoboTwin 的 ``click_bell`` 任务上，PPO 和 GRPO 各使用 4 张 H20 GPU 训练 100 步。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/lingbotvlav2_robotwin_click_bell_ppo_grpo_success_once.png
   :align: center

   GRPO（绿色）与 PPO（蓝色）的训练成功率（``env/success_once``）随 TensorBoard 步数的变化。浅色线为每步记录值，深色线为平滑曲线。

Checkpoint 评测
~~~~~~~~~~~~~~~~~~

下表是 Click Bell 的评测结果。各 checkpoint 均使用相同的 64 个固定环境种子，每条轨迹最多 400 步，``rollout.model.eval_seed=0``。

.. list-table:: LingbotVLA 2.0 在 RoboTwin 任务上的评测结果（n=64）
   :header-rows: 1

   * - 任务
     - 官方权重
     - RLinf-GRPO（第 100 步）
     - RLinf-PPO（第 100 步）
   * - ``click_bell``
     - **100.00%**
     - **100.00%**
     - **100.00%**

官方权重在默认的 0.01 m 相机近裁剪面下达到 100.00%（64/64）。将 ``env.eval.camera_near`` 设为 0.1 时，同一权重的成功率为 78.13%（50/64）：腕部视角看不到夹爪手指，分数差异来自相机设置。

比较 checkpoint 时，保持环境种子、worker placement、batch size 和 ``rollout.model.eval_seed`` 一致。评测的初始噪声由 ``eval_seed`` 决定，不受模型初始化影响。

在 LIBERO 上用 FP8 训练
--------------------------

默认关闭 FP8。下面的 LIBERO 示例在 actor 配置中显式开启 FP8，rollout 仍使用 BF16。

这个示例使用两张昇腾 950 卡，在 LIBERO-10 的任务 0 上训练。actor 对稠密投影和分组计算的路由专家使用逐行 FP8 量化，rollout 保持 BF16。请在 RLinf 仓库根目录执行以下命令，主机上的 CANN 需与 PyTorch 和 torch-npu 2.11.0 兼容。

.. tab-set::

   .. tab-item:: LIBERO

      .. code-block:: bash

         pip install rlinf-cli
         git clone -b rlinf https://github.com/RLinf/lingbot-vla-v2.git
         export LINGBOT_VLA_V2_PATH="$PWD/lingbot-vla-v2"
         git -C "$LINGBOT_VLA_V2_PATH" checkout c1a56c5968d3d7e3856ec081ff6f16c506c3f430
         rlinf install --platform ascend --torch 2.11.0 embodied --model lingbotvlav2 --env libero
         uv pip install --python .venv/bin/python torchao==0.18.0 \
           'torchao-ascend @ git+https://gitcode.com/Ascend/torchao-ascend.git@bd6ae003c35c1c7f2aa429129796dc6e222b0a49'
         .venv/bin/python -c "import torch_npu, torchao_ascend"

      下载策略权重、训练配置、归一化统计量和 Qwen 处理器文件。

      .. code-block:: bash

         hf download Fisher-Wang/lingbot-vla-v2-6b-libero-full-step6000 \
           --revision 71fa33f3ddd5789ec271df24f9fa8509276eb7b5 --local-dir ./lingbot-vla-v2-6b-libero
         hf download Qwen/Qwen3-VL-4B-Instruct \
           --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --exclude '*.safetensors*' \
           --local-dir ./Qwen3-VL-4B-Instruct

加载器在内存中逐个读取权重分片，拆出各个专家的参数。示例使用仓库中配套的机器人映射，输出 7 维相对动作（``raw_delta``）。每个动作块包含 50 步，共 350 个对数概率。

使用绝对位姿权重时，将 ``actor.model.lingbotvlav2.libero_action_mode`` 设为 ``abs_pose``，将 ``actor.model.decoded_action_dim`` 设为 8，并换用该权重配套的训练配置、机器人映射和归一化统计量。策略每步对包含四元数的 8 个分量计算对数概率，再转换为 7 维控制量发给 LIBERO。

固定初始权重和随机种子，分别用 BF16 和 FP8 训练两步。示例已开启路由专家分组计算（``actor.fp8.moe.enable=true``），此时量化方式须为 ``rowwise``。

.. code-block:: bash

   export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
   config=examples/embodiment/config/libero_10_grpo_lingbotvlav2_fp8.yaml
   rlinf train "$config" --check
   rlinf train "$config" actor.fp8.enable=false runner.max_steps=2 runner.logger.experiment_name=libero_bf16
   rlinf train "$config" actor.fp8.enable=true runner.max_steps=2 runner.logger.experiment_name=libero_fp8

检查损失和梯度范数是否为有限值。观察 rollout 与 actor 重算的对数概率平均绝对差（``actor/rollout_train_logprob_gap``）和联合对数概率的最大绝对差（``actor/rollout_train_joint_logprob_gap_max``）。后者超过 100 时，示例会中止训练。评估训练效果时，去掉两步限制，比较奖励和成功率曲线。

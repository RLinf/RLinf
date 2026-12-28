OpenPI 监督微调
===============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ 视觉-语言-动作模型。

本页介绍如何在 RLinf 中使用与官方 JAX 数值对齐的原生 PyTorch OpenPI 实现，对 π₀ / π₀.₅ 执行 **全量监督微调（SFT）**，用于真机直接部署或后续强化学习（RL）冷启动。其他 OpenPI 场景（RL、视觉短期记忆与真机端到端指南）请见 :doc:`OpenPI 总览 <openpi_index>`。

概览
----

在 LeRobot 数据集上以 FP32 主权重 + BF16 计算、FSDP 与可选 EMA 微调官方 OpenPI π₀ / π₀.₅ 基座权重，随后直接评测或导出为独立 OpenPI 部署 checkpoint。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      π₀ · π₀.₅

   .. grid-item-card:: 方法
      :text-align: center

      全量 SFT · VQA co-training · EMA

   .. grid-item-card:: 数据集
      :text-align: center

      LIBERO · BEHAVIOR-1K · RoboTwin · 自定义 LeRobot

   .. grid-item-card:: 硬件
      :text-align: center

      NVIDIA CUDA · 1 张及以上 GPU（推荐 80 GB；开启 ``gradient_checkpointing`` 可用 48 GB）· :ref:`天数智芯 CoreX <sft-openpi-hardware>`

| **你将完成：** 安装环境 → 下载 LeRobot v2.0/v2.1 数据集并计算 ``norm_stats.json`` → 将官方 JAX 基座权重转为 FP32 → 启动 ``rlinf train`` → 直接评测。
| **前置条件：** :doc:`安装指南 </rst_source/start/installation>` · ``gsutil``\ （或 ``gcloud``，用于拉取官方 JAX checkpoint）· LeRobot v2.0 / v2.1 格式数据集（JSONL 元数据 + ``data/``；暂不直接支持 LeRobot v3.0 Parquet 元数据）。

.. _sft-openpi-hardware:

安装与运行
----------

.. include:: _setup_common.rst

``examples/sft/config/`` 下的参考 SFT 配置：

.. list-table::
   :header-rows: 1
   :widths: 22 40 16 22

   * - 任务
     - 实验配置（``examples/sft/config/``）
     - 模型模板
     - ``config_name``
   * - LIBERO π₀.₅（推荐）
     - ``libero_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_libero``
   * - LIBERO π₀.₅ + VQA Co-Train
     - ``libero_vqa_cotrain_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_libero``
   * - LIBERO π₀
     - ``libero_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_libero``
   * - :ref:`ManiSkill 末端预插入 <maniskill-eef-preinsert>`
     - ``maniskill_peg_preinsert_eef_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_maniskill_eef_rot6d``
   * - BEHAVIOR-1K π₀.₅
     - ``behavior_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_behavior``
   * - RoboTwin π₀
     - ``robotwin_adjust_bottle_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_aloha_robotwin``
   * - RoboTwin π₀.₅
     - ``robotwin_adjust_bottle_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_aloha_robotwin``
   * - 真机 Franka π₀
     - ``realworld_bin_relocation_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_realworld``
   * - 真机双臂 ARX X5 π₀.₅
     - ``realworld_sft_openpi_dual_arx5_tcp_rot6d.yaml``
     - ``model/pi0_5``
     - ``pi05_dualarx5_tcp_rot6d``
   * - 自定义 LeRobot
     - ``custom_sft_openpi.yaml``
     - ``model/pi0`` / ``pi0_5``
     - ``pi0_custom``

.. tab-set::

   .. tab-item:: LIBERO (π₀.₅ / π₀)
      :sync: libero

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

      **2. 下载数据集并计算归一化统计**

      下载 LIBERO LeRobot v2.1 数据集，并使用与训练完全一致的 ``--config-name`` 计算 ``norm_stats.json``。向 ``--repo-id`` 传入绝对路径时，统计文件会直接写入该数据集目录下的 ``norm_stats.json``：

      .. code-block:: bash

         hf download physical-intelligence/libero --repo-type dataset --local-dir ./libero-data
         LIBERO_DATA_DIR="$(realpath ./libero-data)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_libero \
           --repo-id "${LIBERO_DATA_DIR}"

      .. warning::

         ``--config-name`` **必须与训练配置一致，切勿混用 π₀ 与 π₀.₅ 的统计文件**。例如 ``pi0_libero`` 开启了增量动作变换而 ``pi05_libero`` 关闭了该项，混用会导致动作归一化严重偏移。

      **3. 将官方 JAX 基座权重转为 FP32**

      官方 JAX ``pi05_base`` / ``pi0_base`` checkpoint 以 **FP32** 存储。请直接导出为 FP32 ``model.safetensors``\ （避免提前截断为 BF16 导致前 50 步起步 loss 偏高）：

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/

         # 转换为 RLinf OpenPI FP32 权重（π₀ 模型需追加 --no-pi05）
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model ./checkpoints/jax/pi05_base \
           --input-norm-stats "${LIBERO_DATA_DIR}/norm_stats.json" \
           --output-model ./pi05_base_openpi \
           --output-norm-stats ./pi05_base_openpi/physical-intelligence/libero/norm_stats.json \
           --action-dim 32 \
           --action-horizon 10 \
           --max-token-len 200

      按具体任务调整 ``--action-horizon``\ （LIBERO π₀.₅ / ManiSkill 为 10，双臂 Franka / 双臂 ARX X5 为 20，BEHAVIOR 为 32，RoboTwin / LIBERO π₀ 为 50）。若已有官方 OpenPI PyTorch checkpoint（键名为 ``paligemma_with_expert.*``），RLinf 加载时可自动映射（也可通过 ``--mode openpi_pytorch_to_openpi`` 预先转换），但仍建议优先从 JAX 权重直接导出 FP32 版本。

      **4. 启动训练**

      .. code-block:: bash

         # π₀.₅（默认开启 FP32 主权重、openpi_cosine 与 EMA=0.999）
         rlinf train libero_sft_openpi_pi05 \
           data.train_data_paths="${LIBERO_DATA_DIR}" \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path="${LIBERO_DATA_DIR}/norm_stats.json"

         # π₀
         rlinf train libero_sft_openpi \
           data.train_data_paths="${LIBERO_DATA_DIR}" \
           actor.model.model_path=./pi0_base_openpi

   .. tab-item:: BEHAVIOR-1K (π₀.₅)
      :sync: behavior

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env behavior
         source .venv/bin/activate

      **2. 下载数据集并准备 FP32 基座权重**

      下载 BEHAVIOR-1K 演示数据集并使用 ``--config-name pi05_behavior`` 计算归一化统计（参照 LIBERO 标签页将 ``pi05_base`` 转为 FP32，其中 ``--action-horizon 32``）：

      .. code-block:: bash

         hf download behavior-1k/2025-challenge-demos --repo-type dataset --local-dir ./2025-challenge-demos
         BEHAVIOR_DATA_DIR="$(realpath ./2025-challenge-demos)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_behavior \
           --repo-id "${BEHAVIOR_DATA_DIR}"

      **3. 启动训练**

      .. code-block:: bash

         rlinf train behavior_sft_openpi_pi05 \
           data.train_data_paths="${BEHAVIOR_DATA_DIR}" \
           data.behavior_dataset_root="${BEHAVIOR_DATA_DIR}" \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path="${BEHAVIOR_DATA_DIR}/norm_stats.json"

      ``data.use_skill: false`` 使用主任务文本；``true`` 按时间窗口从 ``data.task_subtasks`` 取逐帧技能文本（数据集折叠后的 orchestrator 不能作标签）。

   .. tab-item:: RoboTwin (π₀)
      :sync: robotwin

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env robotwin
         source .venv/bin/activate

      **2. 下载数据集**

      下载预处理数据 `adjust_bottle <https://huggingface.co/datasets/RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data>`_\ （可选参考权重 `RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle <https://huggingface.co/RLinf/RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle>`_）：

      .. code-block:: bash

         hf download RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data \
           --repo-type dataset --local-dir ./robotwin-adjust-bottle-data

      参照 LIBERO 标签页将 ``pi0_base`` 转为 FP32（附加 ``--no-pi05 --action-horizon 50``）。

      **3. 启动训练**

      .. code-block:: bash

         rlinf train robotwin_adjust_bottle_sft_openpi \
           data.train_data_paths=./robotwin-adjust-bottle-data \
           actor.model.model_path=./pi0_base_openpi

      切换任务时修改配置中 ``actor.model.openpi_data.norm_stats_path`` 对应的任务子目录即可。

   .. tab-item:: 天数智芯 CoreX
      :sync: iluvatar

      OpenPI π₀.₅ SFT 已在单机 8 卡天数智芯 BI-V150 上完成 RoboTwin ``adjust_bottle`` 任务验证，默认配置 ``robotwin_adjust_bottle_sft_openpi_pi05.yaml`` 使用 GPU ``0-7``。其余 RoboTwin 任务、π₀ 以及 RL 训练暂未在天数智芯平台上验证。

      **1. 安装环境**

      请在已预装天数智芯 CoreX PyTorch 的宿主机或容器中执行安装，``--platform iluvatar`` 会直接复用环境中的 PyTorch。

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env robotwin --platform iluvatar
         source .venv/bin/activate

      **2. 下载数据集并计算归一化统计**

      下载数据集，并使用与训练一致的 ``--config-name pi05_aloha_robotwin`` 计算归一化统计文件：

      .. code-block:: bash

         hf download RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data \
           --repo-type dataset --local-dir ./robotwin-adjust-bottle-data
         ROBOTWIN_DATA_DIR="$(realpath ./robotwin-adjust-bottle-data)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_aloha_robotwin \
           --repo-id "${ROBOTWIN_DATA_DIR}"

      **3. 转换 π₀.₅ 权重**

      下载官方 ``pi05_base`` JAX 权重，并按 ``--action-horizon 50`` 转换为 FP32 权重：

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model ./checkpoints/jax/pi05_base \
           --input-norm-stats "${ROBOTWIN_DATA_DIR}/norm_stats.json" \
           --output-model ./pi05_base_openpi \
           --output-norm-stats ./pi05_base_openpi/physical-intelligence/robotwin/adjust_bottle/norm_stats.json \
           --action-dim 32 \
           --action-horizon 50 \
           --max-token-len 200

      **4. 启动训练**

      若可用卡数少于 8 张，请覆盖 ``cluster.component_placement`` 调整卡数，并保证 ``global_batch_size`` 为 ``micro_batch_size × 卡数`` 的整数倍：

      .. code-block:: bash

         rlinf train robotwin_adjust_bottle_sft_openpi_pi05 \
           data.train_data_paths="${ROBOTWIN_DATA_DIR}" \
           actor.model.model_path=./pi05_base_openpi

   .. tab-item:: 自定义 LeRobot 数据集
      :sync: custom-lerobot

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

      **2. 注册数据配置并计算归一化统计**

      按你的相机键名、状态/动作维度与增量/绝对动作约定修改或注册数据配置（默认 ``pi0_custom``），再传入数据集绝对路径计算 ``norm_stats.json``：

      .. code-block:: bash

         CUSTOM_DATA_DIR="$(realpath ./custom-lerobot-data)"
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi0_custom \
           --repo-id "${CUSTOM_DATA_DIR}"

      **3. 启动训练**

      .. code-block:: bash

         rlinf train custom_sft_openpi \
           data.train_data_paths="${CUSTOM_DATA_DIR}" \
           actor.model.model_path=./pi0_base_openpi \
           +actor.model.openpi_data.norm_stats_path="${CUSTOM_DATA_DIR}/norm_stats.json"

      训练 π₀.₅ 时可复制 ``examples/sft/config/libero_sft_openpi_pi05.yaml`` 作为起点，替换 ``config_name``、``action_dim``、``num_action_chunks`` 与 ``discrete_state_input``。

Action 与 VQA co-training
-------------------------

在 config 中添加 ``data.vqa``，即可同时用机器人 action 数据和 VQA 数据微调 policy。训练步会分别计算 action loss 和 VQA cross-entropy loss，按 ``data.vqa.loss_weight`` 加权合并并在一次反向传播中一起反传。

VQA 数据支持 JSON、JSONL 和 Parquet 格式。每条样本既可用扁平问答字段（问题、可选选项与答案），也可用对话式的 ``messages`` 结构；图片字段支持文件路径或原始字节，留空则为纯文本样本。

.. dropdown:: VQA JSONL 样本示例

   .. code-block:: json

      {"image": "images/frame_001.png", "question": "Which object is to the left of the mug?", "choices": ["bowl", "plate"], "correct_answer": "A"}
      {"messages": [{"role": "user", "content": [{"type": "image", "image": "images/frame_002.png"}, {"type": "text", "text": "Is the gripper open?"}]}, {"role": "assistant", "content": [{"type": "text", "text": "Yes"}]}]}

``data.vqa`` 下的主要配置项如下：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 配置项
     - 说明
   * - ``data.vqa.train_data_paths``
     - VQA 数据文件路径、路径列表或目录。
   * - ``data.vqa.loss_weight``
     - VQA cross-entropy loss 的权重（默认 ``0.2``，需大于 0）。
   * - ``data.vqa.micro_batch_size``
     - 单卡 VQA batch 大小（默认与 ``actor.micro_batch_size`` 一致）。
   * - ``data.vqa.global_batch_size``
     - 每个优化步所有 GPU 的 VQA 总样本数（默认 ``micro_batch_size × world_size``，仅在最后一个同步 micro-batch 上执行一次大 batch VQA 前向，减少 FSDP 通信开销并提升 MFU）。
   * - ``data.vqa.max_token_len``
     - 问答拼接后的最大 token 长度（默认 ``256``）。超长时优先截断问题，保留答案部分计算 loss，并按 64 token 分桶对齐以兼顾 Tensor Core 效率与 ``torch.compile`` 复用。
   * - ``data.vqa.max_images``
     - 单条 VQA 样本固定编码的图片槽位数，取值 0 到 3（默认 ``1``；纯文本 VQA 可设为 ``0``）。
   * - ``data.vqa.tokenizer_path``
     - 可选的本地 SentencePiece ``.model`` 文件或 Hugging Face tokenizer 目录（默认使用 PaliGemma tokenizer）。

完成上方 LIBERO 环境安装、数据准备与基座权重转换后，使用内置 config 启动 LIBERO π₀.₅ 的 action 与 VQA co-training：

.. code-block:: bash

   rlinf train libero_vqa_cotrain_sft_openpi_pi05 \
     data.train_data_paths="${LIBERO_DATA_DIR}" \
     data.vqa.train_data_paths=./vqa-data \
     actor.model.model_path=./pi05_base_openpi

co-training 时保持 ``actor.model.openpi.train_expert_only: False``，确保 VQA 梯度能更新 VLM backbone。训练过程中 TensorBoard 会记录 ``train/loss``、\ ``train/action_loss`` 和 ``train/vqa_loss``。

JAX 对齐与收敛关键配置
----------------------

若新建或修改自己的 SFT 配置（尤其是真机精细操作任务），请务必核对以下 5 项，以保证与官方 OpenPI JAX 收敛曲线和评测成功率严格对齐：

.. important::

   始终保持 **FP32 主权重**\ （``actor.model.precision: fp32``）搭配 ``hybrid_engines/openpi_fsdp@actor.fsdp_config``。若使用普通 FSDP 将主干权重原地存为 BF16 并直接更新，在 2.5e-5 到 5e-5 的小学习率下近一半更新量会舍入归零，导致 loss 早期分离、后期停滞与真机精度大幅下滑。

1. **启用 FP32 主权重与 OpenPI FSDP**：保持 FP32 主权重、BF16 嵌入（``actor.model.openpi.embed_dtype: bf16``）以及下方模板中的混合精度配置。显存紧张时开启 ``gradient_checkpointing: true`` 与 ``gradient_checkpointing_use_reentrant: false``\ （多卡训练配合 ``sharding_strategy: full_shard``），不要把精度降为 BF16。
2. **开启 EMA 提升推理与真机稳定性**：Flow Matching policy 对权重抖动敏感，建议将 ``actor.optim.ema_decay`` 设为 0.99（1k–10k step）或 0.999（10k–30k step，对齐官方 ``pi05_libero``）。EMA 单步开销可忽略，保存 checkpoint 时会自动将 EMA 权重导出为 ``full_weights.pt``\ （原始权重备份为 ``raw_full_weights.pt``），显存紧张可加 ``actor.optim.ema_device: cpu``。
3. **使用 OpenPI 余弦学习率调度**：设置 ``lr_scheduler: "openpi_cosine"``，与官方 JAX 的线性预热（从 ``peak_lr / (warmup + 1)`` 起步）+ 余弦衰减公式一致；旧字段 ``warmup_style`` 已弃用。
4. **区分动作 chunk 与网络预测步长**：``openpi.action_horizon`` 是网络预测长度（默认自动读取 ``config_name`` 对应的官方配置）；``num_action_chunks`` 是环境每次执行的步长。BEHAVIOR 与双臂 Franka 流式加载器按 ``num_action_chunks`` 切分窗口，这两类任务需保持两者相等。
5. **自定义 π₀.₅ 离散状态输入避免提前补零**：开启 ``discrete_state_input: true`` 时，自定义输入变换不要在归一化与分词之前把状态向量补零到 32 维，应交由后续标准状态/动作补零步骤处理，避免补零维度被离散化拼进文本 prompt。

.. dropdown:: 推荐最小配置模板（与官方 JAX 对齐）

   .. code-block:: yaml

      defaults:
        - model/pi0_5@actor.model
        - hybrid_engines/openpi_fsdp@actor.fsdp_config
        - _self_

      actor:
        model:
          precision: fp32
          openpi:
            task: sft
            embed_dtype: bf16
            config_name: "pi05_libero"
        optim:
          lr: 5.0e-5
          adam_beta1: 0.9
          adam_beta2: 0.95
          adam_eps: 1.0e-8
          weight_decay: 1.0e-10
          clip_grad: 1.0
          lr_scheduler: "openpi_cosine"
          lr_warmup_steps: 10000
          total_training_steps: 1000000
          min_lr: 5.0e-5
          ema_decay: 0.999
        fsdp_config:
          strategy: "fsdp"
          sharding_strategy: "full_shard"      # 或 no_shard / shard_grad_op
          use_orig_params: true
          gradient_checkpointing: true
          gradient_checkpointing_use_reentrant: false
          mixed_precision:
            param_dtype: bf16
            reduce_dtype: fp32
            buffer_dtype: fp32

可视化与结果
------------

- **监控训练**：运行 ``tensorboard --logdir ./logs --port 6006`` 观察 ``train/loss``、``train/grad_norm`` 与 ``train/learning_rate``\ （指标定义见 :doc:`训练指标 <../../reference/metrics>`）。
- **直接评测 SFT checkpoint**：OpenPI 评测可直接加载 ``./logs/<timestamp>-<config>/<experiment_name>/checkpoints/global_step_<N>``\ （自动读取其中的 ``full_weights.pt``，开启 EMA 时即为 EMA 权重），无需先转为 ``model.safetensors``。
- **保持评测参数一致**：保持 ``openpi.task: eval``，并使 ``config_name``、动作 chunk 长度与 ``discrete_state_input`` 与训练一致（例如 LIBERO π₀.₅ SFT 使用 ``discrete_state_input: False``）。通过 ``++rollout.model.openpi_data.norm_stats_path=...`` 显式传入训练统计文件（即使评测 YAML 未预声明该字段也能正常覆盖）：

.. code-block:: bash

   rlinf eval libero/libero_spatial_openpi_pi05_eval \
     rollout.model.model_path=./logs/<timestamp>-libero_sft_openpi_pi05/<experiment_name>/checkpoints/global_step_30000 \
     ++rollout.model.openpi.discrete_state_input=False \
     ++rollout.model.openpi_data.norm_stats_path="${LIBERO_DATA_DIR}/norm_stats.json"

如需导出独立 OpenPI 部署目录，可运行 ``python -m rlinf.utils.ckpt_convertor.openpi.convert --mode sft_to_openpi --help`` 查看参数；通用 FSDP / Megatron checkpoint 转换见 :doc:`checkpoint 转换 <../../guides/convertor>`。

.. dropdown:: 附录：内置 OpenPI 配置名称一览

   .. list-table::
      :header-rows: 1
      :widths: 44 56

      * - ``config_name``
        - 数据集 / 环境
      * - ``pi0_libero`` · ``pi05_libero``
        - LIBERO
      * - ``pi0_realworld``
        - 真机 Franka
      * - ``pi05_dualarx5_tcp_rot6d``
        - 真机双臂 ARX X5
      * - ``pi05_ur5e``
        - 真机 UR5e
      * - ``pi05_yam_joint``
        - 真机双臂 YAM
      * - ``pi05_so101_joint``
        - 真机 SO-101
      * - ``pi0_aloha_robotwin`` · ``pi05_aloha_robotwin``
        - RoboTwin（ALOHA）
      * - ``pi05_behavior``
        - BEHAVIOR-1K（流式加载）
      * - ``pi0_maniskill`` · ``pi05_maniskill``
        - ManiSkill
      * - ``pi05_maniskill_eef_rot6d``
        - ManiSkill 末端预插入（10 维动作）
      * - ``pi05_metaworld``
        - MetaWorld
      * - ``pi05_calvin``
        - CALVIN
      * - ``pi05_dexjoco``
        - DexJoCo WaterPlant
      * - ``pi0_custom``
        - 自定义 LeRobot

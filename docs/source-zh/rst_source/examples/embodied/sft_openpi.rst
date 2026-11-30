OpenPI 监督微调
========================================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ 视觉-语言-动作模型。

本页介绍如何在 RLinf 中使用与官方 JAX 数值对齐的原生 PyTorch 实现（``model_type: openpi``）对 π₀ / π₀.₅ 执行 **全量监督微调（SFT）**，作为真机部署或后续强化学习（RL）冷启动的起点。其他 OpenPI 场景（RL、视觉短期记忆、真机端到端与检查点转换）请见 :doc:`OpenPI 总览 <openpi_index>`。

快速开始
----------------------------------------

.. include:: _setup_common.rst

1. 安装环境
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--model openpi`` 会同时安装官方 OpenPI 运行时（transforms 与数据管线）以及 RLinf 的原生 PyTorch 网络实现。按目标环境选择安装命令：

.. tab-set::

   .. tab-item:: LIBERO / 真机 / 自定义
      :sync: openpi-sft-libero

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

   .. tab-item:: BEHAVIOR-1K
      :sync: openpi-sft-behavior

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env behavior
         source .venv/bin/activate

   .. tab-item:: RoboTwin
      :sync: openpi-sft-robotwin

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env robotwin
         source .venv/bin/activate

2. 准备数据集与归一化统计
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **LeRobot 格式版本**：当前 ``openpi`` 依赖 ``lerobot==0.1.0``，本地数据集目录需为 **LeRobot v2.0 / v2.1** 格式（直接包含 ``meta/info.json``、JSONL 元数据与 ``data/`` 目录）；LeRobot v3.0（Parquet 元数据）无法直接加载。
- **计算归一化统计**：使用与训练完全一致的 ``--config-name`` 计算 ``norm_stats.json``\ （默认写入 ``./assets/<config_name>/<repo_id>/norm_stats.json``）：

.. code-block:: bash

   python toolkits/lerobot/calculate_norm_stats.py \
     --config-name pi05_libero \
     --repo-id ./libero-data

.. warning::

   ``--config-name`` **必须与训练配置一致，切勿混用 π₀ 与 π₀.₅ 的统计文件**。例如 ``pi0_libero`` 开启了增量动作变换（``extra_delta_transform=True``），而 ``pi05_libero`` 关闭了该项，混用会导致动作归一化严重偏移。

3. 准备 FP32 基座权重
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

官方 JAX ``pi05_base`` / ``pi0_base`` 权重以 **FP32** 存储。请使用 RLinf 转换器导出 FP32 ``model.safetensors``\ （避免提前截断为 BF16 造成起步 loss 偏移），并可传入第 2 步生成的统计文件：

.. code-block:: bash

   mkdir -p ./checkpoints/jax
   gcloud storage cp --recursive gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/

   # 转换为 RLinf OpenPI FP32 权重（π₀ 模型需追加 --no-pi05）
   python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
     --input-model ./checkpoints/jax/pi05_base \
     --input-norm-stats ./assets/pi05_libero/libero-data/norm_stats.json \
     --output-model ./pi05_base_openpi \
     --output-norm-stats ./pi05_base_openpi/physical-intelligence/libero/norm_stats.json \
     --action-dim 32 \
     --action-horizon 10 \
     --max-token-len 200

- 按具体任务调整 ``--action-horizon``\ （LIBERO π₀.₅ / ManiSkill 为 10，双臂 Franka 为 20，BEHAVIOR 为 32，RoboTwin / LIBERO π₀ 为 50）。
- 若已有官方 OpenPI PyTorch 权重（键名为 ``paligemma_with_expert.*``），RLinf 加载时可自动在内存中映射，也可通过 ``--mode openpi_pytorch_to_openpi`` 预先转换；但仍建议优先从官方 JAX 权重直接导出 FP32 版本。

4. 启动训练
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

各任务预设配置位于 ``examples/sft/config/``，启动时通过 Hydra CLI 覆盖本地路径即可：

.. list-table:: 预设配置一览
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
   * - LIBERO π₀
     - ``libero_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_libero``
   * - BEHAVIOR-1K π₀.₅
     - ``behavior_sft_openpi_pi05.yaml``
     - ``model/pi0_5``
     - ``pi05_behavior``
   * - RoboTwin π₀
     - ``robotwin_adjust_bottle_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_aloha_robotwin``
   * - 真机 Franka π₀
     - ``realworld_bin_relocation_sft_openpi.yaml``
     - ``model/pi0``
     - ``pi0_realworld``
   * - 自定义 LeRobot
     - ``custom_sft_openpi.yaml``
     - ``model/pi0`` / ``pi0_5``
     - ``pi0_custom``

.. tab-set::

   .. tab-item:: LIBERO (π₀.₅ / π₀)
      :sync: libero

      .. code-block:: bash

         # π₀.₅（默认开启 FP32 master weights、openpi_cosine 与 EMA=0.999）
         bash examples/sft/run_vla_sft.sh libero_sft_openpi_pi05 \
           data.train_data_paths=./libero-data \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path=./assets/pi05_libero/libero-data/norm_stats.json

         # π₀
         bash examples/sft/run_vla_sft.sh libero_sft_openpi \
           data.train_data_paths=./libero-data \
           actor.model.model_path=./pi0_base_openpi

   .. tab-item:: BEHAVIOR-1K (π₀.₅)
      :sync: behavior

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh behavior_sft_openpi_pi05 \
           data.train_data_paths=./2025-challenge-demos \
           data.behavior_dataset_root=./2025-challenge-demos \
           actor.model.model_path=./pi05_base_openpi \
           actor.model.openpi_data.norm_stats_path=./assets/behavior-1k/2025-challenge-demos/norm_stats.json

      - ``data.use_skill: false`` 使用主任务文本；``true`` 按时间窗口从 ``data.task_subtasks`` 取逐帧技能文本（数据集折叠后的 orchestrator 不能作标签）。

   .. tab-item:: RoboTwin (π₀)
      :sync: robotwin

      先下载预处理数据 `adjust_bottle <https://huggingface.co/datasets/RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data>`_\ （可选参考权重 `RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle <https://huggingface.co/RLinf/RLinf-Pi0-NEW-RoboTwin-SFT-adjust_bottle>`_）：

      .. code-block:: bash

         hf download RLinf/RoboTwin-adjust_bottle-official-demo_clean50-Pi0_processed-data \
           --repo-type dataset --local-dir ./robotwin-adjust-bottle-data

         bash examples/sft/run_vla_sft.sh robotwin_adjust_bottle_sft_openpi \
           data.train_data_paths=./robotwin-adjust-bottle-data \
           actor.model.model_path=./pi0_base_openpi

      切换任务时修改配置中 ``actor.model.openpi_data.norm_stats_path`` 对应的任务子目录即可。

   .. tab-item:: 自定义 LeRobot 数据集
      :sync: custom-lerobot

      按你的相机键名、状态/动作维度与增量/绝对动作约定修改或注册 ``dataconfig``\ （默认 ``pi0_custom``），先用第 2 步计算 ``norm_stats.json``，再启动训练：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh custom_sft_openpi \
           data.train_data_paths=./custom-lerobot-data \
           actor.model.model_path=./pi0_base_openpi \
           +actor.model.openpi_data.norm_stats_path=./assets/pi0_custom/custom-lerobot-data/norm_stats.json

      训练 π₀.₅ 时可复制 ``examples/sft/config/libero_sft_openpi_pi05.yaml`` 作为起点，替换 ``config_name``、``action_dim``、``num_action_chunks`` 与 ``discrete_state_input``。

JAX 对齐与收敛关键配置
----------------------------------------

若新建或修改自己的 SFT 配置（尤其是真机精细操作任务），请务必核对以下 5 项，以保证与官方 OpenPI JAX 收敛曲线和评测成功率严格对齐：

.. important::

   **1. 必须启用 FP32 Master Weights + openpi_fsdp（最关键）**

   - 正确写法：``actor.model.precision: fp32`` + ``actor.model.openpi.embed_dtype: bf16`` + 引入 ``hybrid_engines/openpi_fsdp@actor.fsdp_config``\ （并配 ``mixed_precision: {param_dtype: bf16, reduce_dtype: fp32, buffer_dtype: fp32}``）。
   - **切勿使用** ``precision: null`` / ``bf16`` **搭配普通** ``hybrid_engines/fsdp``：这会将主干权重原地存为 BF16 并直接做 BF16 AdamW 更新。在 ``2.5e-5 ~ 5e-5`` 的小学习率下，近一半的参数更新量会因 BF16 尾数舍入归零，导致 loss 早期分离、余弦衰减后期停滞、真机精细操作成功率大幅下滑。
   - 显存紧张时优先使用 ``sharding_strategy: full_shard`` + ``gradient_checkpointing: true``\ （``use_reentrant: false``），**不要**\ 通过把 ``precision`` 降为 ``bf16`` 来省显存。

2. **开启 EMA（提升推理与真机评测成功率）**

   - Flow Matching 策略对权重抖动敏感，建议对齐官方开启 ``actor.optim.ema_decay: 0.99``\ （1k–10k step）或 ``0.999``\ （10k–30k step，对齐官方 ``pi05_libero``）。
   - EMA 不改变训练前向/反向过程，单步开销可忽略；保存 checkpoint 时会自动将 EMA 权重导出为 ``actor/model_state_dict/full_weights.pt``\ （原始训练权重同步备份为 ``raw_full_weights.pt``），评测直接加载即自动生效。单卡显存紧张可加 ``actor.optim.ema_device: cpu``。

3. **使用 OpenPI 余弦学习率调度**

   - 设置 ``lr_scheduler: "openpi_cosine"``，与官方 JAX 的线性预热（从 ``peak_lr / (warmup + 1)`` 起步）+ 余弦衰减公式完全一致；旧字段 ``warmup_style`` 已弃用。

4. **区分动作 chunk 与网络预测步长**

   - ``openpi.action_horizon`` 是网络预测长度（默认自动读取 ``config_name`` 对应的官方配置）；``num_action_chunks`` 是环境每次执行的步长。BEHAVIOR 与双臂 Franka 流式加载器按 ``num_action_chunks`` 切分窗口，这两类任务需保持两者相等。

5. **自定义 π₀.₅ 离散状态输入注意事项**

   - 开启 ``discrete_state_input: true`` 时，自定义 ``Inputs`` transform **不要**\ 在归一化与分词之前把状态向量补零 pad 到 32 维（应由后续 ``PadStatesAndActions`` 在分词之后补零），否则补零维度会被离散化拼进文本 prompt，污染输入。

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

评测与监控
----------------------------------------

- **监控训练**：运行 ``tensorboard --logdir ./logs --port 6006`` 观察 ``train/loss``、``train/grad_norm`` 与 ``train/learning_rate``\ （指标定义见 :doc:`训练指标 <../../reference/metrics>`）。
- **直接评测 SFT Checkpoint**：``openpi`` 评测可直接加载 ``.../checkpoints/global_step_<N>``\ （自动读取其中的 ``full_weights.pt``，开启 EMA 时即为 EMA 权重），无需先转为 ``model.safetensors``。
- **保持评测参数一致**：设置 ``openpi.task: eval``，保持 ``config_name`` 与 ``num_action_chunks`` 与训练一致，并 **显式传入训练时的** ``norm_stats_path``：

.. code-block:: bash

   bash evaluations/run_eval.sh robotwin robotwin_adjust_bottle_openpi_eval \
     rollout.model.model_path=./logs/checkpoints/global_step_30000 \
     rollout.model.openpi_data.norm_stats_path=./pi0_base_openpi/physical-intelligence/robotwin/adjust_bottle/norm_stats.json

如需导出独立 OpenPI 部署目录，可运行 ``python -m rlinf.utils.ckpt_convertor.openpi.convert --mode sft_to_openpi --help`` 查看参数；通用 FSDP / Megatron 检查点转换见 :doc:`检查点转换 <../../guides/convertor>`。

.. dropdown:: 附录：内置 ``config_name`` 注册表

   .. list-table::
      :header-rows: 1
      :widths: 44 56

      * - ``config_name``
        - 数据集 / 环境
      * - ``pi0_libero`` · ``pi05_libero``
        - LIBERO
      * - ``pi0_realworld``
        - 真机 Franka
      * - ``pi05_yam_joint``
        - 真机双臂 YAM
      * - ``pi05_so101_joint``
        - 真机 SO-101
      * - ``pi0_aloha_robotwin``
        - RoboTwin（ALOHA）
      * - ``pi05_behavior``
        - BEHAVIOR-1K（流式加载）
      * - ``pi0_maniskill`` · ``pi05_maniskill``
        - ManiSkill
      * - ``pi05_metaworld``
        - MetaWorld
      * - ``pi05_calvin``
        - CALVIN
      * - ``pi05_dexjoco``
        - DexJoCo WaterPlant
      * - ``pi0_custom``
        - 自定义 LeRobot

Qwen3.5 具身规划器（InSync，EB-ALFRED）
========================================

在 EB-ALFRED 上使用单回合 :doc:`GRPO </rst_source/reference/algorithms/grpo>`\ ，基于 FSDP2 与 SGLang 训练 `InSync <https://arxiv.org/abs/2612.04415>`__ 的 Qwen3.5-4B 规划器。奖励来自 InSync 的环境池：它在 AI2-THOR 中执行生成的计划，返回 ``R = S - λV``\ ，即任务成功减去 λ 乘以 world-state verifier 判出的不一致数。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen3.5-4B（InSync SFT）

   .. grid-item-card:: 算法
      :text-align: center

      GRPO（FSDP2 + SGLang）

   .. grid-item-card:: 任务
      :text-align: center

      具身规划（EB-ALFRED）

   .. grid-item-card:: 硬件
      :text-align: center

      单机（4–8 张 GPU）+ CPU 环境池

| **你将完成：** 安装 agentic 环境 → 启动 InSync 环境池 → 渲染训练 prompt → 使用 ``insync`` 奖励运行 ``run_main_grpo_vqa.sh``\ 。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · ``sglang == 0.5.12.post1`` 与 ``transformers == 5.6.1``\ （Qwen3.5 需要 transformers 5）。

单回合模式下，规划器针对一个渲染状态一次写出完整计划，得到一个奖励，形式与视觉问答相同。InSync 论文训练的是多回合（执行反馈后重新规划，并使用逐回合 advantage），因此本配方的结果不能与论文直接比较。

安装与运行
----------

.. tab-set::

   .. tab-item:: Qwen3.5-4B（EB-ALFRED）

      **1. 安装环境**

      安装 agentic 环境，再安装支持 Qwen3.5 的 transformers 版本：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --no-apex && source .venv/bin/activate
         uv pip install transformers==5.6.1

      **2. 下载模型与数据**

      下载 InSync 的 SFT 规划器与 RL 数据（下文记作 ``$D``\ ）：

      .. code-block:: bash

         hf download insync-robotics/ebalfred-qwen35-sft --local-dir ./ebalfred-qwen35-sft
         D=$PWD/ebalfred-insync-data
         hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $D

      **3. 启动环境池**

      环境池运行在 InSync 的 ``embench`` 环境中，只需要 CPU 与 X server。按 `InSync EmbodiedBench README <https://github.com/InSync-robotics/InSync/tree/main/embodiedbench>`__ 的 Setup 一节与其 TRAINING.md 的 Data 一节完成准备，后者还会写出环境池读取的 ALFRED-train 划分。然后在 InSync 的 ``embodiedbench/`` 目录下运行：

      .. code-block:: bash

         DISPLAY=:1 python -m insync_eb.pool --buffer $D/buffer.jsonl --frames ./frames \
             --workers 16 --session-workers 0 --displays 1.0 --lam 0.5 --port 18765
         curl localhost:18765/health

      **4. 渲染训练 prompt**

      在同一环境与目录下，把起始帧渲染成 RLinf VLM 数据集的 parquet 格式；\ ``--start`` 与 ``--count`` 用于选取 buffer 状态的范围：

      .. code-block:: bash

         python <RLinf>/examples/reasoning/prepare_insync_data.py \
             --buffer $D/buffer.jsonl --out ./insync_train.parquet

      **5. 启动训练**

      使用 ``examples/reasoning/config/vqa/qwen3.5-4b-grpo-fsdp-insync.yaml`` 启动单机训练（actor、rollout 与 reward 共置在全部 GPU 上）：

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_vqa.sh qwen3.5-4b-grpo-fsdp-insync \
           rollout.model.model_path=./ebalfred-qwen35-sft \
           data.train_data_paths='["./insync_train.parquet"]' \
           data.val_data_paths='["./insync_train.parquet"]' \
           reward.pool_url=http://localhost:18765

.. dropdown:: 数据格式与进阶配置（可选）

   每行包含 ``prompt``\ （\ ``<image>`` 加 EmbodiedBench 的规划器 prompt）、\ ``images``\ （起始帧的 PNG 字节）与 ``answer``\ （奖励发往环境池 ``/score`` 的 buffer 状态序号）。

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - 选项
        - 作用
      * - ``reward.pool_url`` / ``reward.max_workers``
        - 环境池地址与并发 ``/score`` 请求数。请求失败时按退避重试（\ ``reward.retries``\ ，默认 8 次），仍失败记 0 分。
      * - ``data.apply_chat_template_kwargs.enable_thinking``
        - ``False``\ ：SFT 规划器训练时关闭了 thinking。
      * - ``actor.fsdp_config.use_liger_kernel``
        - ``False``\ ：Liger kernel 不支持 Qwen3.5。
      * - ``runner.val_check_interval``
        - ``-1``\ ：验证会经过同一个环境池打分。

   每步向环境池发送 ``rollout_batch_size × group_size`` 个计划，\ ``--workers`` 需随之调整。训练侧的 Gated DeltaNet 层在安装 `flash-linear-attention <https://github.com/fla-org/flash-linear-attention>`__ 后明显更快。

可视化与结果
------------

使用 ``tensorboard --logdir ./logs --port 6006`` 查看训练进度；指标定义见 :doc:`训练指标 </rst_source/reference/metrics>`\ 。

从 SFT 检查点出发，在 4 张 GPU 上以每步 8 个 prompt × 8 个样本训练 10 步，平均奖励从 0.45 升到 0.74，80 组中 54 组非退化。

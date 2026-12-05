Qwen3.5 具身规划器（InSync）
============================

在 EB-ALFRED 上使用单轮 :doc:`GRPO </rst_source/reference/algorithms/grpo>`\ ，基于 FSDP2 与 SGLang 训练 `InSync <https://arxiv.org/abs/2612.04415>`__ 的 Qwen3.5-4B 规划器。奖励来自 InSync 的环境池：它在 AI2-THOR 中执行生成的计划，返回 ``R = S - λV``\ ，即任务成功减去 λ 乘以世界状态校验器检出的不一致数。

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
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · ``sglang == 0.5.12.post1`` 与 ``transformers == 5.6.1``\ ，均由 agentic 环境安装。

单轮模式下，规划器针对一个渲染状态一次写出完整计划，得到一个奖励，形式与视觉问答相同。InSync 论文训练的是多轮（执行反馈后重新规划，并使用逐轮 advantage），因此本配方的结果不能与论文直接比较。

安装与运行
----------

中国大陆用户可在 ``install.sh`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。

所有步骤在同一个 shell 中运行：第 3、4 步切换到 InSync 的环境，第 5 步切回 RLinf 的环境。

.. tab-set::

   .. tab-item:: Qwen3.5-4B（EB-ALFRED）

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --no-apex && source .venv/bin/activate
         export RLINF=$PWD

      **2. 下载模型与数据**

      下载 InSync 的 SFT 规划器与 RL 数据：

      .. code-block:: bash

         export D=$RLINF/ebalfred-insync-data
         hf download insync-robotics/ebalfred-qwen35-sft --local-dir $RLINF/ebalfred-qwen35-sft
         hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $D

      **3. 启动环境池**

      环境池运行在 InSync 的 ``embench`` 环境中，只需要 CPU 与 X server。按 `InSync EmbodiedBench README <https://github.com/InSync-robotics/InSync/tree/main/embodiedbench>`__ 的 Setup 一节与其 TRAINING.md 的 Data 一节完成准备，后者还会写出环境池读取的 ALFRED-train 划分。然后在 InSync 的 ``embodiedbench/`` 目录下后台启动环境池。\ ``--lam`` 即 ``R = S - λV`` 中的 λ，\ ``--workers`` 为 AI2-THOR 模拟器个数：

      .. code-block:: bash

         DISPLAY=:1 nohup python -m insync_eb.pool --buffer $D/buffer.jsonl --frames ./frames \
             --workers 16 --session-workers 0 --displays 1.0 --lam 0.5 --port 18765 > pool.log 2>&1 &
         curl localhost:18765/health

      **4. 渲染训练 prompt**

      在同一环境与目录下，把起始帧渲染成 RLinf VLM 数据集的 parquet 格式；\ ``--start`` 与 ``--count`` 用于选取 buffer 状态的范围：

      .. code-block:: bash

         python $RLINF/examples/reasoning/prepare_insync_data.py \
             --buffer $D/buffer.jsonl --out $RLINF/insync_train.parquet

      **5. 启动训练**

      使用 ``examples/reasoning/config/vqa/qwen3.5-4b-grpo-fsdp-insync.yaml`` 启动单机训练（actor、rollout 与 reward 共置在全部 GPU 上）：

      .. code-block:: bash

         cd $RLINF && source .venv/bin/activate
         bash examples/reasoning/run_main_grpo_vqa.sh qwen3.5-4b-grpo-fsdp-insync \
           rollout.model.model_path=$RLINF/ebalfred-qwen35-sft \
           data.train_data_paths="[\"$RLINF/insync_train.parquet\"]" \
           data.val_data_paths="[\"$RLINF/insync_train.parquet\"]"

.. dropdown:: 数据格式与进阶配置（可选）

   每行包含 ``prompt``\ （\ ``<image>`` 加 EmbodiedBench 的规划器 prompt）、\ ``images``\ （起始帧的 PNG 字节）与 ``answer``\ （奖励发往环境池 ``/score`` 的 buffer 状态序号）。

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - 选项
        - 作用
      * - ``reward.pool_url`` / ``reward.max_workers``
        - 环境池地址与并发 ``/score`` 请求数。请求失败时按退避重试（\ ``reward.retries``\ ，默认 8 次），全部失败则训练步报错停止。
      * - ``data.apply_chat_template_kwargs.enable_thinking``
        - ``False``\ ：SFT 规划器训练时关闭了 thinking。
      * - ``actor.fsdp_config.use_liger_kernel``
        - ``False``\ ：Liger kernel 不支持 Qwen3.5。
      * - ``runner.val_check_interval``
        - ``-1``\ ：验证会经过同一个环境池打分。

   每步向环境池发送 ``rollout_batch_size × group_size`` 个计划，\ ``--workers`` 需随之调整。执行 ``uv pip install flash-linear-attention`` 可为 Qwen3.5 的线性注意力层提供 kernel，训练明显更快。

可视化与结果
------------

使用 ``tensorboard --logdir ./logs --port 6006`` 查看训练进度；指标定义见 :doc:`训练指标 </rst_source/reference/metrics>`\ 。

从 SFT 检查点出发，在 4 张 GPU 上以每步 8 个 prompt × 8 个样本完整跑通 10 步，80 组中有 54 组的 8 个样本奖励不全相同。每步抽取新的状态，每步平均奖励随该批的难度变化：

.. list-table::
   :header-rows: 1

   * - 步
     - 0
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 7
     - 8
     - 9
   * - 平均奖励
     - 0.45
     - 0.31
     - −0.08
     - −0.13
     - −0.14
     - 0.36
     - 0.13
     - 0.54
     - 0.63
     - 0.74

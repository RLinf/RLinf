在 OGBench 上训练离线 QAM
================================

用 RLinf 的原生 PyTorch QAM 从 OGBench 离线数据集训练 flow policy，再到模拟器中评估成功率。本示例采用 AntMaze 导航任务，每个训练 seed 使用一张 GPU。

概览
----

训练只使用固定的离线数据，评估则运行完整 episode，检查 policy 的任务完成情况。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      QAM

   .. grid-item-card:: 模型
      :text-align: center

      Flow MLP policy

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      OGBench AntMaze

   .. grid-item-card:: 训练
      :text-align: center

      离线

| **你将完成：** 安装 → 使用一个随机种子训练 → 恢复训练或评估 checkpoint → 观察 ``eval/success``\ 。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · 一张 NVIDIA GPU · 首次运行时下载 OGBench 数据。

任务
~~~~

示例配置对应以下任务及观测、动作维度：

.. list-table::
   :header-rows: 1

   * - 任务
     - 状态 / 动作维度
     - 配置
   * - ``antmaze-large-navigate-singletask-task1-v0``
     - 29 / 8
     - ``ogbench_qam_offline.yaml``

评估默认每个 worker 运行一个环境。设置 ``env.eval.auto_reset=false`` 和 ``env.eval.early_stop_on_done=false`` 后，也可以并行评估多个环境。每个环境独立保存 episode seed、回报、长度、成功标记和终点状态。本示例的动作 chunk 长度为 1。训练也支持较长的动作 chunk，并在 episode 边界补齐数据；其他任务和 chunk 长度仍需单独测试。

QAM 的工作方式
--------------

多个 critic 为候选动作打分。Slow flow policy 学习数据集中的动作分布，fast flow policy 则利用沿 flow 反向传播的价值梯度改进动作。评估使用 fast policy。算法参考见 `QAM 官方实现 <https://github.com/ColinQiyangLi/qam/tree/2726d767c9a0a7a46d49693f0391f73dc2cf58ac>`_\ 。本示例覆盖离线训练，在线微调不在支持范围内。

安装与运行
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: NVIDIA CUDA
      :sync: cuda

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git
         cd RLinf
         pip install rlinf-cli || pip install ./cli
         rlinf install embodied --env ogbench
         source .venv/bin/activate

      **2. 启动训练**

      .. code-block:: bash

         rlinf train ogbench_qam_offline actor.seed=10001

默认使用单卡训练 100 万步，每 5 万步评估 50 个回合，每 25 万步保存一次检查点。请为数据、日志和检查点至少预留 1 GiB。

.. dropdown:: 双卡训练

   全局批量为 256 时，两张卡每次更新各处理 128 个样本。

   .. code-block:: bash

      rlinf train ogbench_qam_offline \
        actor.use_fsdp_wrap=true cluster.component_placement.actor=0-1 actor.micro_batch_size=128

.. dropdown:: 恢复训练或并行评估

   在仓库根目录选择上述单卡示例最近保存的第 25 万步检查点。沿用保存时的种子和训练模式。

   .. code-block:: bash

      ckpt=$(ls -dt "$PWD"/logs/*-ogbench_qam_offline/qam-antmaze-offline/checkpoints/global_step_250000 | head -1)

   **恢复训练**

   .. code-block:: bash

      rlinf train ogbench_qam_offline runner.resume_dir="$ckpt"

   **仅评估**

   .. code-block:: bash

      rlinf train ogbench_qam_offline runner.resume_dir="$ckpt" runner.only_eval=true \
        env.eval.total_num_envs=2 env.eval.early_stop_on_done=false

.. dropdown:: 训练多个独立种子

   .. code-block:: bash

      for seed in 10001 20002 30003; do
        rlinf train ogbench_qam_offline actor.seed="$seed"
      done

可视化与结果
------------

.. list-table:: AntMaze 单卡离线训练
   :header-rows: 1

   * - 训练步数
     - 训练种子（1 个）
     - 评估回合数
     - GPU
     - 训练提交
     - eval/success
   * - 1,000,000
     - 10001
     - 50
     - NVIDIA A800-SXM4-80GB
     - 53ebde23
     - 0.9800

启动 TensorBoard 查看各次独立运行：

.. code-block:: bash

   tensorboard --logdir ./logs --port 6006

每次运行的事件文件和实际使用的配置位于 ``<log_directory>/tensorboard/``\ 。可重点观察下表中的指标，指标定义见 :doc:`训练指标 <../../reference/metrics>`\ 。

.. list-table::
   :header-rows: 1

   * - 指标
     - 观察内容
   * - ``train/critic_loss``\ 、\ ``train/flow_loss``\ 、\ ``train/adj_loss``
     - Critic、slow policy 和 fast policy 的损失是否为有限值
   * - ``eval/success``
     - 成功 episode 的比例
   * - ``eval/return``\ 、\ ``eval/episode_len``
     - 平均原始 episode 回报与长度
   * - ``eval/num_trajectories``
     - 已完成的评估 episode 数量

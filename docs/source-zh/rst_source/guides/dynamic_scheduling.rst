动态弹性调度
============

动态调度（Dynamic Scheduling）在训练运行期根据系统各组件（actor / rollout / inference）的实时状态，秒级动态调整与迁移资源，以提升整体吞吐与资源利用率。它依托于 Megatron-LM 的在线扩缩容能力（秒级扩缩）与 SGLang/vLLM 的请求迁移功能，在不终止训练的前提下弹性重分配集群中的 GPU 资源。

如需通用调度器层的运行期 worker 组扩缩容、动态加节点与故障容错能力，见 :doc:`elastic_scaling`。

在线扩缩机制
------------

在线扩缩（也称弹性训练）可以在 1 秒内完成 GPU 切换，动态调整训练资源。你可以根据集群可用性、任务需求或资源优化目标，实时调整训练使用的 GPU 和节点数量。

什么是在线扩缩？
~~~~~~~~~~~~~~~~

自动扩缩指的是在训练过程中能够 **向上扩缩** （增加更多资源）或 **向下缩减** （释放部分资源），同时保持训练的连续性和模型状态的一致性。

在使用 Megatron-LM 进行 RL 训练时，这包括：

- **向上扩缩**：增加节点/GPU 来提升训练吞吐量
- **向下缩减**：释放节点/GPU，将资源腾出来给其他任务
- **并行策略调整**：动态改变 Megatron 的并行策略（TP/PP/DP/CP）

系统会自动处理以下内容：

- 模型参数在新的并行配置中的重新分布
- 优化器状态的迁移
- 通信组的重建
- 训练状态的同步

为什么在线扩缩很重要？
~~~~~~~~~~~~~~~~~~~~~~

在 RLinf 的分离式模式下结合细粒度流水线时，rollout 和 inference 阶段通常会在 actor 阶段结束前就完成。此时，可以在 **几秒内** 将 rollout 和 inference 所使用的资源重新分配给 actor 阶段，从而加速 actor 的训练，并提升整个系统的性能。

优势与收益
~~~~~~~~~~

**性能收益：**

- **吞吐提升**：为瓶颈组件临时增加 GPU，加快整体训练速度
- **资源利用率更高**：及时将空闲资源分配给有效计算
- **总时长缩短**：动态调度通常可减少 20–50% 的总训练时长（视任务与集群而定）

**运行特性：**

- **训练不断点**：扩缩与迁移过程无需停止训练
- **一致性保障**：在扩缩过程中保持模型与训练状态一致

动态调度实践
------------

动态调度指在训练过程中，根据不同阶段的瓶颈与负载变化，按需将 GPU 资源在各组件之间迁移与扩缩：

- 扩容：在某组件成为性能瓶颈时，为其临时增加 GPU
- 缩容：当某组件阶段性闲置时，回收 GPU 以服务其他组件

如何使用动态调度
~~~~~~~~~~~~~~~~

前置依赖
^^^^^^^^

动态调度需要 ElasticMegatron 和 NVIDIA 官方的 **Megatron-LM 0.11**。``rlinf install agentic`` 默认安装 Megatron-LM 0.18。在 RLinf 根目录运行以下命令，让 Python 优先加载 0.11 版本。

.. code-block:: bash

    git clone -b core_r0.11.0 https://github.com/NVIDIA/Megatron-LM.git ../Megatron-LM-011
    git clone https://github.com/infinigence/ElasticMegatron.git ../ElasticMegatron
    export PYTHONPATH="$PWD/../Megatron-LM-011:$PWD/../ElasticMegatron${PYTHONPATH:+:$PYTHONPATH}"

在 ``examples/reasoning/config/math/qwen2.5-1.5b-grpo-megatron-dynamic.yaml`` 中填好模型和数据集路径，然后在同一终端启动训练。

.. code-block:: bash

    rlinf train qwen2.5-1.5b-grpo-megatron-dynamic

配置示例
^^^^^^^^

原有分离流水模式配置如下：

.. code-block:: yaml

    cluster:
      num_nodes: 1
      component_placement:
        rollout: 0-3
        inference: 4-5
        actor: 6-7

基于原有分离流水模式配置，打开自动调度相关配置，并保证组件顺序满足 ``actor -> rollout -> inference``。如果组件顺序不满足，actor 无法扩容。

.. code-block:: yaml

    cluster:
      num_nodes: 1
      auto_scheduler: True
      use_pre_process_policy: True
      use_wait_before_last_iter_policy: False
      component_placement:
        actor: 0-1
        rollout: 2-5
        inference: 6-7

调度策略
~~~~~~~~

开启动态调度后，运行时调度器会依据各组件的进展与队列长度决定是否调整资源。典型动作包括：

- rollout 待执行任务量较少时，触发 rollout 迁移，释放部分 rollout 资源以扩容 actor
- rollout 或 inference 执行结束时，释放资源给 actor 扩容

可选策略
~~~~~~~~

- ``use_pre_process_policy``

  1. 每轮迭代的前期，优先将 actor 资源临时转移给 rollout；
  2. 调度器检测到合适时机后，再从 rollout 归还部分资源给 actor；
  3. 适用于序列较长（rollout 开销大）的场景，最大化流水效率。

- ``use_wait_before_last_iter_policy``

  1. 每轮迭代中，actor 最后一个 iter 开始前，先等待 rollout 与 inference 完成；
  2. 随后 actor 获得全部资源扩容训练；
  3. 得益于流水特性，rollout/inference 通常早于 actor 完成，调度恰当时可利用全集群资源完成最后一次 actor 计算。

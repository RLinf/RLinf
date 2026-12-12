接入模型 checkpoint
=====================

如果 FSDP worker 只训练一个模型，沿用默认保存流程即可。要把独立的 critic、数据游标或回放缓冲区一起存下来，在训练 worker 中声明这些状态。同步和异步保存共用这份声明。配置和恢复步骤见 :doc:`../guides/resume`\ 。

选择扩展接口
------------

先按状态的归属选择接口。表中的 FSDP 接口都由 ``FSDPModelManager`` 提供，按需覆盖即可。

.. list-table::
   :header-rows: 1
   :widths: 29 34 37

   * - 要保存的内容
     - 扩展接口
     - 恢复方式
   * - 主模型及其优化器、学习率调度器
     - 沿用默认实现
     - 框架恢复训练状态和已启用的 EMA
   * - 多个模型或多组优化器
     - ``get_checkpoint_components()``
     - 框架按同一份组件列表逐个加载
   * - 计数器、数据游标等额外状态
     - ``get_checkpoint_state(step)``
     - 在 ``load_checkpoint_state(load_path)`` 中读取
   * - 有自己存储格式的回放缓冲区等资源
     - ``save_checkpoint_assets(save_path)`` 同步写入
     - 在同一个加载接口中恢复

理解一次保存
------------

所有 worker 都写完后，runner 才把这一步标记为可恢复。

1. runner 用 ``CheckpointManager.prepare_save()`` 等待上一步保存结束，在本步目录创建 ``.in_progress`` 标记。
2. 每个 worker 调用 ``save_checkpoint()``\ 。返回 ``True`` 表示仍有后台写入。runner 用 ``wait_for_save()`` 跟踪这些 worker，再用 ``register_save()`` 登记本步完成后要执行的操作。
3. 训练期间，runner 轮询后台任务。各个 rank 都成功后，runner 才发布延后写入的数据文件、移除标记，再清理旧 checkpoint。同步保存可以在登记时直接完成这一步。
4. 正常退出前，runner 等待未完成的写入并释放资源。训练或写盘报错时，runner 关闭队列，保留未完成标记。上一次完整的 checkpoint 仍可用于恢复。

两个后端都要防止后续训练改写本步快照。它们共用 ``CheckpointTask``\ 。``poll()`` 查询进度，``wait()`` 等待写入结束，``close()`` 等待并释放资源。后台写入失败后，再次等待仍会抛出异常。

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - 后端
     - 快照如何与训练隔离
     - 谁负责写盘
   * - FSDP
     - ``CheckpointWriter`` 按相对路径区分 CPU 缓冲区。主模型和 EMA 使用同一套写入逻辑，在换回原始参数前固定 EMA 快照。
     - 每个 worker 用一个后台线程按顺序写入。分布式 checkpoint（DCP）使用独立的 Gloo 通信组。
   * - Megatron
     - 复用已同步的 CPU 卸载缓冲区，覆盖前等待上一次写入结束。
     - Megatron 原生队列保存分布式训练状态。自定义 worker 在调用父类保存方法后，应把返回值传回 runner。

为 FSDP worker 添加状态
-----------------------

实现示例
~~~~~~~~

假设 actor 已经创建主模型和独立的 critic。critic 有自己的优化器，不使用学习率调度器。每个 rank 还用一个 CPU 标量张量记录下一条样本的位置。将以下代码保存到 ``policy_state.py``\ 。

.. code-block:: python

   from pathlib import Path

   import torch
   from rlinf.hybrid_engines.fsdp.strategy.checkpoint import ModelCheckpoint


   class PolicyState:
       def get_checkpoint_components(self) -> list[ModelCheckpoint]:
           return [
               ModelCheckpoint(".", self.model, self.optimizer, self.lr_scheduler),
               ModelCheckpoint(
                   "critic", self.critic, self.critic_optimizer, [],
                   export_full_weights=False,
               ),
           ]

       def get_checkpoint_state(self, step: int) -> dict[str, dict]:
           return {f"cursor_{self._rank}.pt": {"step": step, "cursor": self.cursor}}

       def load_checkpoint_state(self, load_path: str) -> None:
           path = Path(load_path) / f"cursor_{self._rank}.pt"
           state = torch.load(path, map_location="cpu", weights_only=True)
           self.cursor.copy_(state["cursor"])

在已有训练 worker 的基类列表中，将这个 mixin 放在 ``EmbodiedFSDPActor`` 前面。也可以直接把三个方法写到 worker 中。沿用原来的启动入口，按 :doc:`../guides/resume` 开启异步保存。

每个 ``ModelCheckpoint`` 依次指定路径、模型、优化器和学习率调度器。没有优化器或调度器就传空列表。默认格式为 ``dcp``\ 。如果恢复时保持相同的分片布局，也可以设置 ``checkpoint_format="local_shard"``\ ，让各 rank 分别存文件。示例中的 ``export_full_weights=False`` 只关闭完整权重导出，critic 仍会保存训练分片。

调用顺序
~~~~~~~~

1. 所有 rank 按相同顺序返回组件。路径相对于 worker 的保存目录。各组件的路径必须互不重复，且每步保持一致。``.`` 代表主模型，沿用管理器的卸载和 EMA 设置。覆盖这个方法会替换整个组件列表。要保留默认的主模型，可以在 ``super().get_checkpoint_components()`` 返回的列表中追加组件。
2. 框架先保存各组件，再为额外状态创建快照。每个 rank 写自己的游标文件。共享文件只由一个 rank 返回对应条目。收集数据时如果用到集合通信，所有 rank 都要参与。
3. 框架调用资源保存接口。自定义格式的文件要在该方法返回前写完，写入错误应直接抛出。
4. 恢复时，框架先加载所有组件和主模型的 EMA，再调用额外状态加载接口。示例要求游标文件存在。如果要兼容旧 checkpoint，在这里明确缺失文件时如何初始化游标。

在每个模型的 ``ModelCheckpoint`` 中列出该模型的所有优化器。异步保存期间，训练可以继续下一轮前向和反向传播。如果后台仍在读取优化器的 CPU 张量，RLinf 会等写盘完成后再让 ``optimizer.step()`` 更新这些张量。

.. warning::

   如果要在 ``step()`` 之外原地修改优化器状态，请先调用 ``self.finalize_async_checkpoint(blocking=True)``\ 。

多优化器的例子见 ``rlinf/workers/actor/fsdp_sac_policy_worker.py``\ 。要把多个网络分别存到不同目录，可参考 ``rlinf/workers/actor/fsdp_iql_policy_worker.py``\ 。

在 CPU 上验证游标恢复
---------------------

在已安装 RLinf 的环境中，进入 ``policy_state.py`` 所在目录，运行以下命令。这里直接调用写入器，单独验证额外状态的异步快照和恢复。

.. code-block:: bash

   python - <<'PY'
   from pathlib import Path
   from tempfile import TemporaryDirectory

   import torch
   from policy_state import PolicyState
   from rlinf.hybrid_engines.fsdp.strategy.checkpoint import (
       CheckpointWriter, FSDPCheckpointTask,
   )

   worker = PolicyState()
   worker._rank = 0
   worker.cursor = torch.tensor(17)
   with TemporaryDirectory() as root:
       task = FSDPCheckpointTask(pin_memory=False, thread_count=1)
       task.start()
       try:
           writer = CheckpointWriter(root, task)
           for name, state in worker.get_checkpoint_state(50).items():
               writer.write_extra(state, str(Path(root) / name))
           worker.cursor.zero_()
       finally:
           task.close()
       worker.load_checkpoint_state(root)
       assert worker.cursor.item() == 17
       print(worker.cursor.item())
   PY

程序应输出 ``17``\ 。实际训练中再保存并恢复一次，检查主模型和 critic 的优化器步数，以及各 rank 读取的下一条样本。

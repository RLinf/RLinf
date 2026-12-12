弹性扩缩容与容错
================

在训练中途动态增减 worker、向集群加入新机器，或在单个 worker、数据通道崩溃后自动恢复，无需重启整个作业。集群算力中途变化，或不希望单点故障打断长时间训练时，可以按下面步骤配置。

前置条件
--------

开始前请确认已满足以下条件：

- 已按 :doc:`multi_node` 搭好 Ray 集群（单机任务会自动拉起 Ray）。
- 已有节点上存在空闲 GPU，或有额外机器准备加入同一个 Ray head 节点。
- 了解 :doc:`../concepts/placement` 中的硬件映射方式。

运行时扩缩 Worker 组
--------------------

先按初始 GPU 启动 worker 组，运行中传入新的 placement 策略来扩容，或传入目标 rank 列表来缩容。

下面示例在 GPU 0 和 GPU 1 上启动两个 worker，随后扩容到 GPU 2 并只初始化新增 rank，再缩容移除 rank 1，最后再次扩容复用 rank 1：

.. code-block:: python

   from rlinf.scheduler import Cluster, FlexiblePlacementStrategy, Worker


   class RolloutWorker(Worker):
       def setup(self):
           return f"ready on rank {self._rank}"

       def step(self, batch):
           return (self._rank, batch)


   cluster = Cluster(num_nodes=1)
   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
   )
   workers.setup().wait()

   # 扩容到 GPU 2（返回新分配的 rank 列表 [2]），只初始化新增 rank。
   new_ranks = workers.scale_up(FlexiblePlacementStrategy([[2]]))
   workers.execute_on(*new_ranks).setup().wait()

   # 优雅缩容移除 rank 1 并释放 GPU 1。
   workers.scale_down([1])

   # 优先复用编号最小的已释放 rank（返回 [1]）。
   reused_ranks = workers.scale_up(FlexiblePlacementStrategy([[1]]))
   workers.execute_on(*reused_ranks).setup().wait()

缩容提供优雅与强制两种方式：

- **优雅缩容**\ （默认，``force=False``）：先正常关闭目标 rank，再更新存活 rank 的成员状态并释放 GPU。
- **强制缩容**\ （``force=True``）：不等待在途任务结束，直接终止目标进程。适用于其他 rank 正在执行长任务或目标 rank 无法自行退出的场景。

下一次扩容会优先复用编号最小的已释放 rank，与之通信的点对点通信组和数据通道会在下次传输时自动重连。

训练中途动态加入节点
--------------------

训练启动后可随时加入新机器，不必在配置里把 ``cluster.num_nodes`` 提前设为最大节点数。

在新机器上激活与 head 节点一致的 Python 环境，设置唯一的 ``RLINF_NODE_RANK`` 后加入集群：

.. code-block:: bash

   export RLINF_NODE_RANK=1
   ray start --address='<head_ip>:6379'

其中 ``<head_ip>`` 为其他节点可访问的 head 节点 IP；如果 head 使用了自定义端口，将 ``6379`` 替换为对应端口。

集群会在后台自动发现新节点并登记它的 GPU。\ ``ray start`` 完成后，直接把新节点的全局卡号传给扩容接口即可。

.. warning::

   ``ray start`` 启动时会固化当前终端的环境变量，必须在每台机器启动 Ray 之前导出 ``RLINF_NODE_RANK`` 和通信网卡变量。

   在多网卡 RoCE 集群中，如果不同卡号对应的 RDMA 网卡位于相互隔离的 rail 子网，跨卡号的点对点传输可能发生 RDMA 超时。请在 head 节点与新加入节点启动 Ray 前统一设置 ``RLINF_COMM_NET_DEVICES=eth0``、``NCCL_IB_DISABLE=1`` 与 ``NCCL_SOCKET_IFNAME=eth0``\ （将 ``eth0`` 替换为节点间互通的以太网卡名）。

配置容错与恢复
--------------

容错由两个独立开关控制：崩溃后是否自动重启并重放调用，以及遇到不可恢复故障时主控进程退出还是继续运行。

开启自动重启与调用重放
~~~~~~~~~~~~~~~~~~~~~~

启动 worker 组时同时将 ``max_restarts`` 和 ``max_func_retries`` 设为非零值（``-1`` 表示不限次数）：

.. code-block:: python

   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
       max_restarts=3,
       max_func_retries=3,
   )

远程调用期间如果 worker 进程崩溃，RLinf 会重启故障 rank、重置相连的点对点通信组和数据通道，并只在这个 rank 上重放失败的调用。健康 rank 的已有结果保持不变。

如果希望通道进程崩溃时也自动重建（默认关闭，崩溃直接向上抛错以保持快速失败），在创建通道时传入 ``auto_recovery=True``\ ：

.. code-block:: python

   from rlinf.scheduler import Channel

   rollout_channel = Channel.create("Rollout", auto_recovery=True)

不可恢复故障后继续运行
~~~~~~~~~~~~~~~~~~~~~~

默认（``failover=True``）下，rank 发生不可恢复故障会直接终止主控进程。如果希望保留存活 rank 并由 runner 自行处理故障，可在启动时设置 ``failover=False``，或在运行期调用 ``workers.set_failover_mode(False)``\ ：

- **未开启自动重启时**\ （默认 ``max_restarts=0``、``max_func_retries=0``）：失效 rank 会自动从活跃成员中摘除，\ ``.wait()`` 返回部分结果并在失效 rank 对应位置填入 ``None``。
- **已开启自动重启时**：rank 耗尽 ``max_restarts`` 或 ``max_func_retries`` 上限后，\ ``.wait()`` 会向主控进程抛出执行异常，主控进程保持运行。

.. code-block:: python

   from rlinf.scheduler import WorkerGroupFuncExecutionError

   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
       max_restarts=1,
       max_func_retries=1,
       failover=False,
   )
   # 也可以在运行期动态切换：
   # workers.set_failover_mode(False)

   try:
       results = workers.step(batch).wait()
   except WorkerGroupFuncExecutionError:
       # 同步并清理已失效 rank，随后继续使用存活 rank 或扩容补齐。
       dead_ranks = workers.sync_worker_state()

如果只想对单次远程调用定制错误处理方式（不修改整个 worker 组的全局配置，也避免误杀 router、buffer 等健康服务进程），可以为该次调用指定错误处理策略：

- **仅抛异常不摘除**\ （``on_error=ErrorPolicy.RAISE``）：跳过组的 ``max_restarts`` / ``max_func_retries`` 重试预算，在首次失败时直接从 ``.wait()`` 抛出执行异常，主控进程和目标 worker 均保持存活且不被摘除。
- **摘除失败 rank**\ （``on_error=ErrorPolicy.PRUNE``）：跳过组的 ``max_restarts`` / ``max_func_retries`` 重试预算，在首次失败时立即摘除失败 rank 并在对应位置返回 ``None``，不抛异常。
- **快速失败**\ （``on_error=ErrorPolicy.FAILOVER``）：先按组的自动恢复预算重试，遇到不可恢复错误时直接终止主控进程。

.. code-block:: python

   from rlinf.scheduler import ErrorPolicy, WorkerGroupFuncExecutionError

   # 扩容新增候选 rank，并将 setup 阶段异常直接抛给调用方，不终止主控进程也不自动摘除目标 worker。
   new_ranks = workers.scale_up(FlexiblePlacementStrategy([[2]]))
   try:
       workers.execute_on(*new_ranks, on_error=ErrorPolicy.RAISE).setup().wait()
   except WorkerGroupFuncExecutionError:
       workers.scale_down(new_ranks, force=True)

   # 作用于组内全部活跃 rank（例如单例 router 或 buffer worker）。
   try:
       workers.on_error(ErrorPolicy.RAISE).step(batch).wait()
   except WorkerGroupFuncExecutionError:
       pass

延伸阅读
--------

- :doc:`../concepts/elastic_scaling`：支撑运行期扩缩容与通信自动恢复的槽位和实例模型。
- :doc:`../reference/api/worker`：worker 组及扩缩容、容错参数的完整 Python API 参考。

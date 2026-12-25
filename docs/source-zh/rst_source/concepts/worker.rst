Worker 与 WorkerGroup
=====================

``Worker`` 与 ``WorkerGroup`` 是 RLinf 的核心执行抽象。Actor、rollout、env、reward、critic 和 agent 等角色都继承自 ``Worker``，从而可以灵活部署到任意节点或加速器，并按组统一调度。完整 API 签名见 :doc:`../reference/api/worker`。

Worker
------

一个 ``Worker`` 对应一个远程进程或计算单元。继承 ``Worker`` 后，组件自动获得以下能力：

- 按 ``Cluster`` 分配运行在指定节点与加速器上。
- 与同组或跨组的其他 worker 执行点对点与集合通信。
- 自动注入分布式运行所需的环境变量（``MASTER_ADDR``、``MASTER_PORT``、``RANK``、``LOCAL_RANK`` 与 ``WORLD_SIZE``）。

WorkerTimer
~~~~~~~~~~~

RLinf 内置轻量级计时工具，可直接统计 worker 方法与子步骤耗时。

**上下文管理器用法**：

.. code-block:: python

   class MyWorker(Worker):
       def run_training(self, batch):
           with self.worker_timer("run_training"):
               return self.train_step(batch)

       def train_step(self, batch): ...

**装饰器用法**：

.. code-block:: python

   class MyWorker(Worker):
       @Worker.timer("run_training")
       def run_training(self, batch):
           return self.train_step(batch)

       @Worker.timer("train_step")
       def train_step(self, batch): ...

**获取耗时指标**：

.. code-block:: python

   handle = worker_group.run_training(...)
   result = handle.wait()
   timing = handle.consume_durations()  # dict: tag -> duration

计时 tag 会在 worker group 内跨 rank 聚合（默认按 ``max`` 归约），外层与嵌套子函数的 tag 都会一并返回。

WorkerInfo
~~~~~~~~~~

``WorkerInfo`` 保存单个 worker 的运行时元信息，便于节点间交换位置与设备信息而无需额外远程查询：

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - 属性
     - 说明
   * - ``address``
     - 该 worker 的层级化 ``WorkerAddress``。
   * - ``rank``
     - 该 worker 在所属组内的 rank 编号。
   * - ``cluster_node_rank``
     - 承载该 worker 的节点编号。
   * - ``accelerator_rank``
     - 分配给该 worker 的加速器编号。
   * - ``node_ip``
     - 承载该 worker 的节点 IP 地址。
   * - ``available_accelerators``
     - 该 worker 可见的全局加速器设备列表。

WorkerAddress
~~~~~~~~~~~~~

``WorkerAddress`` 用“根组名 + rank 路径”为每个 worker 提供唯一层级地址，例如 ``"ActorGroup:0"``、``"ActorGroup:1"``；若 worker 创建子 worker，则继续追加 rank（如 ``"ActorGroup:0:0"``）。通过 ``get_name()``、``get_parent_rank()``、``get_parent_address()`` 与 ``get_child_address(rank)`` 可以跨组寻址。

通信方法
~~~~~~~~

``Worker`` 提供三种通信方式：

- **点对点通信**：``send(object, dst_group_name, dst_rank, async_op=False)`` 与 ``recv(src_group_name, src_rank, async_op=False)`` 用于传输任意 Python 对象或 CPU 与 GPU 混合张量；直接张量收发接口面向已预分配缓冲区的单张量高效传输。底层传输由 ``Connection`` 完成（见 :ref:`collectivegroup_p2p`）。
- **Worker HTTP 服务**：``create_http_server(name, register=False)``\ （传入 ``register=True`` 时自动将地址登记到集群连接管理器）、``connect_http_server(url_or_name)`` 与配套关闭方法用于创建并连接基于同一调度连接层的 HTTP 端点（见 :doc:`http_transport`）。
- **数据通道（Channel）**：``create_channel(name, node_id=0, maxsize=0)`` 与 ``connect_channel(name)`` 连接到 FIFO 队列，供 worker 通过 ``put()``、``get()`` 与 ``get_batch()`` 交换数据（见 :doc:`channel`）。

WorkerGroup
-----------

``WorkerGroup`` 用于统一启动并管理同一类 worker：

- **组创建**：``MyWorker.create_group(...).launch(cluster, placement_strategy=placement)`` 根据 placement 策略确定 worker 数量与物理位置（见 :doc:`placement`），自动注入环境变量并交由 ``Cluster`` 创建各 Ray actor。
- **并行方法调用**：在组上调用 worker 方法时，所有 rank 并行执行该方法。对返回的句柄调用 ``.wait()`` 即可收集结果。若只需部分 rank 执行，使用 ``execute_on(ranks)`` 指定这些 rank。

重放调用前恢复 worker 状态
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

worker 重启后可能要先重新加载模型，才能继续执行之前的任务。在 ``launch()`` 中将 ``max_restarts`` 和 ``max_func_retries`` 都设为非零值即可启用自动恢复。构造函数可以通过 :attr:`self.is_restarted <rlinf.scheduler.Worker.is_restarted>` 判断是否为重启，通过 :attr:`self.restart_count <rlinf.scheduler.Worker.restart_count>` 读取重启次数。部分 rank 重启时，只要最小 rank 仍在运行，新 worker 就沿用它的 master 地址。

调度器在新 worker 注册并同步状态后调用 ``on_restart(info)``，等钩子执行成功再重放调用。你可以用同步或异步方法实现这个钩子。参数 :class:`~rlinf.scheduler.WorkerRestartInfo` 记录了该 rank 的 placement、上一实例的 ID 和待重放的调用。例如，可查看 ``info.pending_calls``，判断初始化函数是否还会执行。后续方法仍能通过 :attr:`self.restart_info <rlinf.scheduler.Worker.restart_info>` 读取这些信息。

钩子执行失败会消耗一次重启机会。其他 rank 可能还在执行任务，因此钩子只适合恢复本地状态，应避免在其中发起集合通信。

如果分布式进程组需要一起重建，启用自动恢复后，可在 ``launch()`` 中设置 ``restart_group_on_failure=True``。任一 rank 故障时，当前组的所有 rank 一起重启，包括空闲的 rank。任一构造函数或钩子失败都会回滚整轮重启。调度器保留已收集的结果，等所有钩子执行成功后，只重放未完成的调用。

开启自动恢复后，可在 ``launch()`` 中设置 ``standby=True``，为每个 rank 预热一个 Python 进程，这会额外占用主机内存。可通过 ``standby_initializers`` 指定由 ``"模块:函数"`` 组成的元组，并重写 :meth:`~rlinf.scheduler.Worker.standby_environment` 提供导入所需的环境变量。预热函数不能连接 Ray 或初始化分布式进程组。若备用进程尚未就绪或环境不匹配，调度器会改用冷启动。重启成功后会补充备用进程。

停止 Worker
~~~~~~~~~~~

停止整组 worker 时，调用 ``group.shutdown()`` 等待关闭钩子执行完毕，超时后继续停止 worker。要中断指定 rank 上的任务，可调用 ``group.scale_down(ranks, force=True)`` 跳过关闭钩子。

调度器批量注销选中的 worker，随后通知仍存活的通信对端。注销时检查实例 ID 和槽位代数，防止迟到的请求误删同一 rank 上的替代 worker。

延伸阅读
--------

- :doc:`../reference/api/worker`：``Worker`` 与 ``WorkerGroup`` 完整 API 文档。
- :doc:`placement`：将 worker 组映射到硬件的 placement 策略。
- :doc:`elastic_scaling`：支撑运行期扩缩容与故障容错的槽位和实例模型。
- :doc:`channel`：基于队列的跨组数据通信。

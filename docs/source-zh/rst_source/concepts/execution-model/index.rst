执行模型
========

当你需要理解 RLinf 任务如何运行，以及 worker 如何交换工作时，使用这些概念页。

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 概念
     - 内容
   * - :doc:`RLinf 执行流程 <../execution_flow>`
     - 跨代码、进程与核心抽象的端到端任务流程。
   * - :doc:`M2Flow 编程流程 <../flow>`
     - 将逻辑与调度分离的宏观到微观模型。
   * - :doc:`Worker 与 WorkerGroup <../worker>`
     - 计算单元，以及驱动 worker group 的句柄。
   * - :doc:`Cluster <../cluster>`
     - 集群抽象与资源模型。
   * - :doc:`Channel <../channel>`
     - 用于 worker 间数据交换的异步通道。
   * - :doc:`Trajectory Collector <../trajectory_collector>`
     - 具身算法中的 chunk 所有权、累积和 Actor 输出。
   * - :doc:`Session Server 架构 <../session_server_architecture>`
     - 多轮 Agent 与具身工作流统一的 rollout 数据面架构。
   * - :doc:`连接与点对点通信 <../collective>`
     - 对称连接、双面点对点/广播传输与异步工作句柄。
   * - :doc:`HTTP 高性能传输 <../http_transport>`
     - 对外暴露普通 HTTP 接口，RLinf 客户端自动切换到共享内存、TCP、IPC 或 CCL 传输。
   * - :doc:`环境服务与沙箱 <../env_server>`
     - 统一客户端-服务端环境运行时、多实例显存共享，以及进程、工作区与容器沙箱隔离。

.. toctree::
   :hidden:

   RLinf 执行流程 <../execution_flow>
   M2Flow 编程流程 <../flow>
   Worker 与 WorkerGroup <../worker>
   Cluster <../cluster>
   Channel <../channel>
   Trajectory Collector <../trajectory_collector>
   Session Server 架构 <../session_server_architecture>
   连接与点对点通信 <../collective>
   HTTP 高性能传输 <../http_transport>
   环境服务与沙箱 <../env_server>

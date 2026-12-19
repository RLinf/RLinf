连接与点对点通信
================

该组件在 RLinf 统一传输层之上，为 Worker 之间提供 **严格保序**、带 **异步句柄** 的点对点（P2P）和广播数据传输。它包含两个对外层：

- **ClusterRendezvous**：每个 Worker 持有的建连协调器，通过集群连接管理器交换对端元信息，为参与通信的 Worker 构建对称连接规格。
- **Connection**：对称的多 rank 通信端点，统一提供保序的 P2P ``send``/``recv``、直接预分配张量收发以及 ``broadcast``，自动路由 CPU 与加速器数据面。


连接的创建与缓存
----------------------------------------

每个 Worker 持有建连协调器，并按对端集合与连接名缓存连接。多个 Worker 首次收发数据或广播时，主对端向集群连接管理器注册参与者并生成对称规格（排序后的对端列表、master 地址/端口以及单调递增的 epoch），各对端据此确定本端 rank，后续调用直接复用已缓存连接。


.. _collectivegroup_p2p:

点对点通信
-------------------------------------

``Connection`` 是 RLinf 管理对端间点对点与广播通信的核心抽象。它根据协商得到的连接规格确定本端 rank，并在首次收发时 **延迟初始化** 底层传输数据面：

- **CPU 数据面**\ （同机优先 POSIX 共享内存与 Unix 域套接字，跨机走持久化零拷贝 TCP 流）：负责元数据头、控制帧和 CPU tensor。
- **加速器数据面**\ （仅在首次传输加速器 tensor 时懒初始化）：同卡对端走原生设备 IPC 句柄（不支持 IPC 的硬件自动经共享内存转发），跨卡或跨机对端走多通道无状态 CCL（NCCL / RCCL / MCCL / KCCL / BCCL）。

每个方向维护独立的工作队列，存在加速器时绑定专用流，严格保证 send/recv 顺序并避免消息交错。

建立连接后，``Connection`` 提供以下主要 API：

- **Send**：``send(obj, async_op=False)`` 向对端发送单个 tensor 或任意嵌套容器（字典、列表、元组、集合、dataclass、NumPy 数组、CPU 与加速器混合 tensor，以及可序列化的叶子对象）。单个 tensor 走快速通道；嵌套容器单遍拆分为控制骨架、CPU tensor（经 CPU 数据面）与加速器 tensor（经加速器数据面）。

- **Recv**：``recv(async_op=False)`` 从对端接收对象。它先经 CPU 数据面读取协议头，再在各自数据面接收 CPU 与加速器 tensor，并重建原始数据结构。

- **Direct Tensor Send/Recv**：针对仅传输单个张量且接收端已分配好缓冲区的场景专门优化，避免额外的元数据往返。

.. note::
   所有 tensor 都必须连续；非连续 tensor 会触发错误提示。任意嵌套容器中可以同时包含 CPU 与加速器 tensor，系统会自动将它们分发到对应的传输数据面。

.. warning::
   直接张量收发接口 **必须** 配对使用，不要在同一消息中与通用的 ``send``/``recv`` 混用。


昇腾 NPU 原生通信
------------------------

在昇腾 NPU 上，如果当前 torch-npu 构建支持 HCCL，符合条件的通信组会自动通过 HCCL 直接传输设备张量，无需先经 Host 内存和 CPU 数据面中转。启用 HCCL 不需要额外配置。如需强制作业中的所有 NPU 通信组使用 Host staging，可以设置：

.. code-block:: yaml

   cluster:
     collective:
       disable_npu_ccl: true

通信组符合条件是指：组内所有参与者报告的 NPU 型号一致，且没有两个 rank 共用同一块物理 NPU。CPU 张量、型号混合的组以及缺少设备标识的组始终使用 Host staging。同卡对端之间经 Host 共享内存中转张量，因为 NPU 没有与 CUDA IPC 等价的跨进程设备共享机制。

RLinf 会在每个进程中探测一次 HCCL 支持情况。构建不支持 HCCL 时，符合条件的分组会按加速器类型各记录一次 WARNING 并使用 Host staging。具备资格的分组在 transport 初始化时创建 HCCL communicator。

若任一 rank 创建失败，组内所有 rank 会通过 rendezvous store 达成一致，清理已经创建的 HCCL communicator，然后一起回退到 Host staging，避免同一通信组中的 rank 使用不同后端。运行时回退会为每个受影响的分组记录一次 WARNING；可预期的静态回退和显式禁用使用 DEBUG 日志。该开关按作业生效，所有 Worker 必须使用相同的取值。


Tensor 压缩
---------------------------------

当网络传输时间高于额外的 CPU 开销时，可以启用无损 CPU tensor 压缩。压缩是可选的作业级能力：driver 校验一份配置，并将其下发到所有 Worker。

适用范围
~~~~~~~~

压缩作用于 ``Worker.send``/``Worker.recv`` 携带的所有 CPU tensor（及连续 NumPy 数组）：包括单个 tensor，以及从任意嵌套列表、元组、字典、集合或 dataclass 中提取出的 CPU tensor（即使与加速器 tensor 或可序列化叶子对象混合共存）。通过 Worker send/recv 通信的 Channel 会继承相同行为。

非张量的可序列化控制对象、accelerator tensor、``broadcast``，以及直接预分配张量收发不会压缩。这些边界是有意保留的：

- 非张量控制数据和 metadata 通常很小，再执行一次 codec、申请 buffer 并发送压缩头，开销往往高于节省的字节数。
- accelerator tensor 使用高吞吐设备通信（如 CCL 或同设备 IPC）。若在 CPU 上压缩会引入设备同步与主机拷贝，破坏流水线。
- 直接预分配张量收发省略了 metadata 交换，因为接收端已经持有目标缓冲区；可变长度压缩头会破坏该快速路径契约。
- ``broadcast`` 采用多接收端拓扑感知路径，保持原始载荷以确保广播调度与缓冲区生命周期一致。

tensor list 的元素仍然是独立的 wire payload；该功能只减少每个 payload 的字节数，不会将它们拼凑起来。

选择 Codec
~~~~~~~~~~

两种 codec 都是无损的。它们处理连续 CPU tensor 的原始字节，并逐字节恢复原始 dtype 和 shape。压缩和解压缩直接在 tensor 与预分配的 ``torch.uint8`` buffer 之间进行，不会创建中间 Python ``bytes`` object。

.. list-table:: Codec 取舍
   :header-rows: 1
   :widths: 14 30 24 32

   * - Codec
     - 特征
     - Codec 参数
     - 适用情况
   * - ``lz4``
     - 优先保证压缩和解压缩速度，CPU 开销相对较低，但压缩率通常低于 Zstd。
     - ``acceleration`` 控制 LZ4 fast compression。值越高越偏向速度，并可能降低压缩率。
     - CPU 时间敏感，或链路仅中度受限。可以从它开始。
   * - ``zstd``
     - 通常比 LZ4 减少更多 wire bytes，但压缩和解压缩开销更高。
     - ``level`` 控制压缩率与 CPU 的取舍；``max_inflight`` 限制并发复用的 context 数量。
     - 链路足够慢，减少 wire bytes 的收益高于 codec 开销。

请使用有代表性的 payload 实测后再选择。已经压缩或高熵的 tensor 可能无法缩小，而包含大量零值或重复值的 dense tensor 可能有明显收益。LZ4 还存在单 tensor 输入大小上限；不支持的大小会自动走 raw 路径。

配置压缩
~~~~~~~~

.. code-block:: yaml

   cluster:
     collective:
       tensor_buffer_pool:
         max_bytes: 2147483648
       tensor_compression:
         enabled: true
         codec: lz4
         min_bytes: 16384
         excluded_dtypes: [float32]
         acceleration: 1

使用 Zstd 时，用 ``codec`` 选择它，并且只传入 Zstd 参数：

.. code-block:: yaml

   cluster:
     collective:
       tensor_compression:
         enabled: true
         codec: zstd
         min_bytes: 16384
         excluded_dtypes: [float32]
         level: 1
         max_inflight: 4

省略 ``tensor_compression``，或设置 ``enabled: false``，即可使用原始 wire 路径。压缩选项及默认值如下：

.. list-table:: 压缩选项
   :header-rows: 1
   :widths: 20 16 64

   * - 选项
     - 默认值
     - 含义
   * - ``enabled``
     - ``true``
     - 存在 ``tensor_compression`` 配置段时启用压缩。
   * - ``codec``
     - 必填
     - 选择承载本段其余参数的 codec 配置：``lz4`` 或 ``zstd``。
   * - ``min_bytes``
     - ``16384``
     - 跳过 raw byte count 小于该值的 tensor。
   * - ``excluded_dtypes``
     - ``[float32]``
     - 跳过列表中 dtype 对应 tensor 的 codec attempt。设为 ``[]`` 可让所有 dtype
       都参与判断。
   * - codec 参数
     - 由 codec 决定
     - 由所选 codec 声明，并写在同一段中。LZ4 接受 ``acceleration``\ （默认
       ``1``）；Zstd 接受 ``level``\ （默认 ``1``）与 ``max_inflight``\ （默认
       ``4``）。

``codec`` 选择一个 codec 配置类，与之并列的参数也只接受该类声明的字段。契约如下：

.. list-table:: Codec 参数
   :header-rows: 1
   :widths: 16 20 14 50

   * - Codec
     - 参数
     - 默认值
     - 校验与行为
   * - ``lz4``
     - ``acceleration``
     - ``1``
     - 必须不小于 ``1``。值越高，LZ4 用于寻找 match 的时间通常越少，以压缩率换取速度。
       LZ4 是无状态的，因此 Worker 共享一个 codec，不设 acquisition limit。
   * - ``zstd``
     - ``level``
     - ``1``
     - 必须不小于 ``1``。level 越高通常会使用更多 CPU 时间寻找更好的压缩率。
   * - ``zstd``
     - ``max_inflight``
     - ``4``
     - 必须不小于 ``1``。它限制每个 Worker 内由 compression 和 decompression 共享的
       可复用 Zstd codec 数量。codec 繁忙时 sender 不会等待，而是保持 raw transfer；已经
       收到 compressed payload 后，receiver 会等待 codec。

每种 codec 只接受自己的参数：LZ4 会拒绝 ``max_inflight``，Zstd 会拒绝 ``acceleration``，二者都与其他 ``cluster`` 配置项的未知键一样报错。driver 在解析 cluster 配置时统一校验该配置段，并随之下发到所有 Worker；因此 wire metadata 只需标识 codec，receiver 已经持有相同的作业级参数。

``tensor_buffer_pool`` 独立于 ``tensor_compression``。它的 ``max_bytes`` 限制单个 Worker 内 active 与 cached CPU buffer 的总容量，默认值为 2 GiB。配置压缩但省略该段时，会自动提供默认 pool。

运行与回退
~~~~~~~~~~

每个 Worker 在加载作业级配置时会 probe 已配置的系统 codec library，因此缺少依赖会在 Worker 启动期间失败。native codec context 和 buffer 仍然延迟创建：每个 Worker 在加载配置时创建一个空缓冲池，并在首个符合压缩条件的 tensor 出现时创建共享编解码提供器，供该 Worker 的所有 ``Connection`` 复用。LZ4 无锁、无 slot 限制地共享一个无状态 codec；Zstd 则从由 compression 和 decompression 共享的单个有界 LIFO queue 中独占 codec。发送流程如下：

1. 获取 provider 的 codec。LZ4 不会耗尽；Zstd codec queue 饱和时不会等待，本次传输保持 raw。
2. 按原始顺序遍历 CPU tensor，根据 ``min_bytes`` 和 ``excluded_dtypes`` 筛选，并为每个符合条件的 tensor 尝试获取 buffer。当 codec 不支持该 tensor 的大小，或者预算内没有可用 buffer 时，该 tensor 保持 raw。
3. 只有压缩结果小于原始 tensor 时才使用它；否则保持 raw，并直接丢弃该 buffer，而不是将其放入 cache。
4. 在现有 metadata 中发送每个 tensor 的压缩大小。接收端直接将压缩 tensor 恢复到预分配的目标 tensor。
5. 压缩结束后立即释放 codec。仅保持压缩 payload 的 buffer lease，直到同步 payload send 完成，再将 buffer 返回 Worker buffer pool。接收端在 compressed wire payload 到达后才获取 decoder，并在解压完成后立即释放。

同时启用 ``cluster.net_emulation`` 时，bandwidth 按实际压缩后的 CPU tensor bytes 计费，并保留原 payload 的 metadata 估算；raw 或不符合压缩条件的 tensor 仍使用原计费方式。

buffer pool 按 capacity 索引 idle buffer，并查找能够容纳请求的最小 cached size。当其 capacity 不超过请求大小的两倍，或分配精确大小的 buffer 会超出预算时，pool 会复用该 buffer；否则会分配精确大小的新 buffer。相同 size 使用独立 list，active 与 cached 容量共同受 ``max_bytes`` 限制。当新分配需要空间时，pool 会从最大的 idle size bucket 开始淘汰 buffer。buffer acquisition 不会等待；因此 buffer 不可用时，该 tensor 会保持 baseline 行为。

公共依赖安装会安装这两种 codec 所需的 LZ4 和 Zstandard 系统库。请确保所有 Worker 节点使用相同版本的 RLinf，并安装相应的 compression 依赖。


异步 API
---------------------------------

所有 P2P API 都支持异步操作，并在 ``async_op=True`` 时返回可等待的 **work handles**。内部实现中，提供了一个小型的层次结构：

- ``AsyncWork``：抽象基类，包含 ``wait()``、``async_wait()``、``then(func, *args, **kwargs)``、``done()``，以及链式操作辅助函数（``get_next_work()``、``get_last_work()``）。  
- ``AsyncFuncWork``：在前序任务完成时执行 Python 回调，记录一个 CUDA 事件，并可通过 ``then`` 进行链式调用。若回调返回另一个 ``AsyncWork``，则完成会延迟到链中最后的任务完成。  
- **集合与传输工作句柄**：将 ``torch.distributed`` 或 CPU 数据面 socket 工作句柄封装为可等待接口，也支持单步 ``then`` 链式回调。
- **通道工作句柄**：将有序 Channel RPC future 封装为可等待对象。

关键特性：

* **等待：** ``wait()`` 为阻塞式；``async_wait()`` 适合 ``asyncio``，两者都会确保记录的 CUDA 事件完成后返回。  
* **链式调用：** ``then`` 可调度后续回调。  
* **完成检测：** ``done()`` 为非阻塞查询，用于检测底层任务是否完成。  

最小示例：

.. code-block:: python

   # 使用 await 的异步对象 send/recv
   send_work = conn.send(obj, async_op=True)       # AsyncWork
   await send_work.async_wait()                    # 非阻塞等待

   recv_work = conn.recv(async_op=True)            # AsyncWork
   obj = recv_work.wait()                          # 阻塞等待；返回接收到的对象

.. code-block:: python

   # 链式调用后处理步骤
   def postprocess(buf):
       # 例如：转移到 CPU、类型转换或通知其他子系统
       return None

   w = conn.recv_tensor(tensor, async_op=True)     # 接收端预分配的张量
   w2 = w.then(postprocess)                        # AsyncFuncWork
   w2.wait()                                       # 确保 postprocess 完成


延伸阅读
--------

- 在同一连接底座上暴露或连接 HTTP 服务，见 :doc:`http_transport`\ 。
- 基于 Worker 连接的异步队列通信，见 :doc:`channel`\ 。
- 查看 ``Worker`` 通信方法总览，见 :doc:`worker`\ 。

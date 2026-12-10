HTTP 高性能传输
===============

RLinf 的 HTTP 传输层通过标准 ``http://host:port`` 入口传输嵌套字典、PyTorch tensor 和 NumPy 数组，全程不使用 ``pickle``\ 。客户端只需连接一个 HTTP 地址，就会自动协商共享内存、零拷贝 TCP 流、CUDA IPC 或 CCL 通道；外部 HTTP 客户端访问同一路径仍会收到标准 JSON 响应。

启动服务与连接客户端
--------------------

在传输服务端（HTTPTransportServer）上注册二进制帧路由，客户端（HTTPTransportClient）按地址发起调用。默认开启 ``transport="auto"``\ ，业务代码无需配置底层通道：

.. code-block:: python

   import asyncio
   import torch
   from rlinf.scheduler.transport import HTTPTransportClient, HTTPTransportServer


   async def main() -> None:
       server = HTTPTransportServer(host="127.0.0.1", port=0)

       async def echo(payload, request):
           del request
           return {"step": payload["step"], "obs": payload["obs"] + 1.0}

       server.add_frame_route("/echo", echo)

       async with server:
           async with HTTPTransportClient(server.url) as client:
               reply = await client.post_frame(
                   "/echo", {"step": 1, "obs": torch.zeros((256, 256))}
               )
               print(client.active_transport, reply["obs"].shape)


   asyncio.run(main())

``/echo`` 路由同时接受二进制帧（\ ``application/x-rlinf-frame``\ ）与标准 ``application/json`` 请求。使用 ``curl`` 或标准库 ``urllib`` 的客户端直接以 JSON 调用即可，无需额外配置。

自动分层协商与 GPU 直连升级
---------------------------

首次调用 ``post_frame`` 时，客户端请求一次 ``GET /__rlinf_transport__`` 探测对端能力，并自动选择当前拓扑下最快的传输路径：

1. **同机 CPU**\ （\ ``shm``\ ）：连接服务端 Unix 域套接字，将大 tensor 写入有界 POSIX 共享内存池，并在回包时自动回收槽位。
2. **跨机 CPU**\ （\ ``tcp-stream``\ ）：建立长连接 ``TCP_NODELAY`` 二进制流，直接收包到可复用缓冲池，避免中间拷贝。
3. **代理与兼容回退**\ （\ ``ws-stream`` → ``http-frame`` → ``http-json``\ ）：仅开放 HTTP 端口时，自动退化到同端口二进制 WebSocket 或 ``RLF1`` HTTP 帧（支持 LZ4 / Zstd 压缩）；对接非 RLinf 服务时回退为标准 JSON。

请求或响应包含超过 ``direct_threshold_bytes``\ （默认 64 KB）的 GPU tensor，且双端在不同进程并具备加速卡时，``transport="auto"`` 会按需建立 GPU 直连通道来传输 tensor，小体积控制字段仍走二进制流：

- **同机同卡跨进程**\ （按物理 GPU UUID 判定）：选择 CUDA ``ipc``\ ，传递 IPC handle 并在拷贝完成后确认释放。
- **同机跨卡或跨节点 GPU**\ ：自动选择 ``ccl``\ （独立的双 rank NCCL / RCCL / HCCL / MCCL 通信组，不干扰 PyTorch 全局默认进程组）；同机如果 CCL 不可用则回退为 ``ipc``\ 。
- **纯 CPU 负载**\ ：不建立 GPU 通道，也不触发 CUDA 上下文初始化。

在双节点 NVIDIA A100-SXM4-80GB 上实测 16 MB（8 个 tensor）往返 p50 延迟对比如下：

.. list-table::
   :header-rows: 1
   :widths: 24 18 18 24 16

   * - 场景（16 MB）
     - HTTP JSON
     - HTTP Pickle+B64
     - RLinf Transport（\ ``auto``\ ）
     - 相对 Pickle 加速
   * - 同机 CPU
     - 2516.0 ms
     - 176.3 ms
     - 2.18 ms（\ ``uds-shm``\ ）
     - 80.9x
   * - 同机 GPU（同卡）
     - 2478.4 ms
     - 192.1 ms
     - 5.56 ms（\ ``auto -> ipc``\ ）
     - 34.5x
   * - 同机 GPU（跨卡）
     - 2478.4 ms
     - 192.1 ms
     - 1.38 ms（\ ``auto -> ccl``\ ）
     - 139.7x
   * - 跨机 CPU（\ ``eth0``\ ）
     - -
     - 178.4 ms
     - 4.42 ms（\ ``tcp-stream``\ ）
     - 40.3x
   * - 跨机 GPU（eth0 / net1）
     - 2473.8 ms
     - 182.0 ms
     - 8.27 ms（\ ``tcp-stream``\ ）/ 3.10 ms（\ ``ccl``\ ）
     - 22.0x / 58.7x

调度层数据面复用
----------------

RLinf 调度层的通道与集合通信复用同一套传输底层。CPU tensor 侧用 CPUTensorGroup 替代 PyTorch Gloo，同机走共享内存、跨机走零拷贝 TCP（同机 16 MB 速度达 Gloo 的 1.39 倍，跨机 1 KB 速度达 Gloo 的 1.56 倍）；集合通信的对象元数据与 CUDA IPC tensor 也共用零 pickle 编解码器。

自定义数据类型与直连后端
------------------------

二进制编解码器遇到未注册的自定义 Python 类型会直接报错，避免隐式回退到 ``pickle``\ 。如需在 HTTP 传输或集合通信中传递自定义 dataclass，发送前在 BinaryFrameCodec 上显式注册即可。

如需接入新的 RDMA 或硬件厂商直连通道，继承 DirectTensorBackend（实现能力探测与通道创建），并用 ``@DirectTensorBackend.register("my_backend")`` 注册。

延伸阅读
--------

- 在预热环境服务中使用 HTTP 高性能传输，见 :doc:`../guides/env_runtime`\ 。
- 了解调度层的异步队列与集合通信抽象，见 :doc:`channel` 与 :doc:`collective`\ 。

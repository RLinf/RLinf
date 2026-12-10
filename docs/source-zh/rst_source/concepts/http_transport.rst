HTTP 高性能传输
===============

RLinf 的 HTTP 传输层通过标准 ``http://host:port`` 入口传输嵌套字典、PyTorch tensor 和 NumPy 数组，全程免 ``pickle``\ 。客户端只需连接一个 HTTP 地址，就会自动升级为双 rank 调度连接，按拓扑选择共享内存、零拷贝 TCP 流、CUDA IPC 或 CCL；外部客户端访问同一路径仍会收到标准 JSON 响应。

启动服务与连接客户端
--------------------

从 ``rlinf.scheduler`` 顶层直接导入服务端与客户端即可。默认开启 ``transport="auto"``\ ，业务代码无需手动指定传输通道：

.. code-block:: python

   import asyncio
   import torch
   from rlinf.scheduler import HTTPClient, HTTPServer


   async def main() -> None:
       server = HTTPServer(host="127.0.0.1", port=0)

       async def echo(payload):
           return {"step": payload["step"], "obs": payload["obs"] + 1.0}

       server.add_frame_route("/echo", echo)

       async with server:
           async with HTTPClient(server.url) as client:
               reply = await client.post_frame(
                   "/echo", {"step": 1, "obs": torch.zeros((256, 256))}
               )
               print(client.negotiated_transport, reply["obs"].shape)


   asyncio.run(main())

在调度器 worker 内部，可以直接调用内置方法 ``self.create_http_server(name, register=False)`` 与 ``self.connect_http_server(url_or_name)``\ （及配套关闭方法）。开启 ``register=True`` 后，服务地址会自动登记到集群连接管理器，其他 worker 按名称即可连接。

``/echo`` 路由同时支持 RLinf 直连、二进制 WebSocket、\ ``RLF1`` HTTP 帧与标准 ``application/json``\ 。使用 ``curl`` 或标准库 ``urllib`` 的客户端直接发 JSON 即可获得标准 JSON 响应。

连接握手与双面路由
------------------

首次调用 ``post_frame`` 时，\ ``transport="auto"`` 经一次 HTTP 握手交换双方拓扑，建立底层共用调度传输层的双 rank 连接：

1. **CPU 数据面**：同机且共享 IPC 与网络命名空间时，通过 Unix 域套接字通信，大 tensor（≥ 256 KB，默认单槽上限 32 MB）自动切 POSIX 共享内存零拷贝，小消息走内联帧；跨机使用持久 ``TCP_NODELAY`` 零拷贝流。
2. **加速卡数据面**\ （首个 GPU tensor 出现时懒初始化）：载荷包含超过阈值（RPC 默认 64 KB）的 GPU tensor 时，按每张 tensor 的物理 GPU UUID 路由。同卡跨进程走零 pickle CUDA IPC，跨卡或跨节点走独立的双 rank CCL（NCCL / RCCL / MCCL / KCCL / BCCL，不干扰 PyTorch 默认进程组）。纯 CPU 负载不会初始化加速卡数据面或 CUDA 上下文。
3. **CPU 与 GPU 混合载荷**：同一个嵌套字典、列表或 dataclass 同时包含 CPU tensor 与 GPU tensor 时，发送端单次递归拆分，两类张量分别走 CPU 数据面和加速卡数据面，不触发多余的主机与显存拷贝。
4. **代理与外部兼容回退**\ （\ ``ws-stream`` → ``http-frame`` → ``http-json``\ ）：经过七层代理、仅开放 HTTP 端口时，自动退化到同端口二进制 WebSocket 或 ``RLF1`` HTTP 帧（支持 LZ4 / Zstd 压缩）；对接非 RLinf 服务时回退为标准 JSON。

在双节点 NVIDIA A100-SXM4-80GB 上实测 16 MB（8 个 tensor）往返 p50 延迟对比如下（``client.negotiated_transport`` 返回 ``"connection"``\ ，括号内标注底层自动启用的数据面）：

.. list-table::
   :header-rows: 1
   :widths: 24 18 18 24 16

   * - 场景（16 MB）
     - HTTP JSON
     - HTTP Pickle+B64
     - RLinf Connection（\ ``auto``\ ）
     - 相对 Pickle 加速
   * - 同机 CPU
     - 2528.3 ms
     - 173.1 ms
     - 3.01 ms（UDS + SHM）
     - 57.6x
   * - 同机 GPU（同卡）
     - 2538.0 ms
     - 173.9 ms
     - 3.04 ms（CUDA IPC；单张量 0.84 ms / 19.1 GB/s）
     - 57.2x
   * - 同机 GPU（跨卡）
     - 2538.0 ms
     - 173.9 ms
     - 0.82 ms（NCCL；单张量 0.47 ms / 34.4 GB/s）
     - 211.3x
   * - 跨机 CPU（net1）
     - 2608.3 ms
     - 191.0 ms
     - 7.84 ms（TCP 流）
     - 24.4x
   * - 跨机 GPU（net1）
     - 2496.4 ms
     - 175.2 ms
     - 3.55 ms（跨机 NCCL）
     - 49.4x

调度层统一数据面
----------------

集群 worker 间的点对点通信、异步通道与 HTTP 服务端点共用同一套连接与双面传输底座。CPU 数据面以共享内存和零拷贝 TCP 替代 PyTorch Gloo（同机 16 MB 达 Gloo 的 1.39 倍，跨机 1 KB 达 Gloo 的 1.56 倍）。客户端异常退出时，服务端在本地立即回收 CPU 通道与共享内存并本地中止 CCL 通信组，不会阻塞常驻服务。

自定义数据类型
--------------

如需免 pickle 传输自定义 dataclass，发送前调用 ``BinaryFrameCodec.register_wire_dataclass(...)`` 全局注册（或在独立 codec 实例上调用 ``codec.register_dataclass(...)``\ ）即可。

延伸阅读
--------

- 在预热环境服务中使用 HTTP 高性能传输，见 :doc:`../guides/env_runtime`\ 。
- 了解调度层的异步队列与连接通信模型，见 :doc:`channel` 与 :doc:`collective`\ 。

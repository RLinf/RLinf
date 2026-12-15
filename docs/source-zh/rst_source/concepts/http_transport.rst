HTTP 高性能传输
===============

分布式强化学习与具身智能系统经常需要跨进程、跨容器甚至跨机器协作：仿真环境运行在独立虚拟环境中，策略或奖励服务部署在另一台节点上，评测脚本则可能从外部接入。标准 HTTP 非常适合串联这类边界——接入简单、方便调试、天然兼容各种网络代理；但如果直接用 HTTP JSON 或 base64 编码的 pickle 传输几兆到几十兆的图像和 tensor，单步通信就会消耗数百毫秒。

RLinf 的思路是将 **HTTP 控制面** 与 **自动加速数据面** 分离。每个服务对外只暴露一个普通的 ``http://host:port`` 入口和常规 HTTP 路由：外部工具（如 ``curl`` 或第三方客户端）按标准 JSON 直接访问；RLinf 客户端则在首次访问时借同一条 HTTP 链路完成拓扑握手，自动把数据传输升级到双方共同支持的最快通道（共享内存、零拷贝 TCP 流、CUDA IPC 或 CCL）。业务代码保持普通 HTTP 的写法，就能获得接近原生集群通信的延迟与吞吐。

核心理念：HTTP 控制与自动传输优化
---------------------------------

控制面与数据面解耦后，开发者写服务时不用操心底层通信细节，系统却能按部署环境自动跑到最优路径：

- **统一入口，内外兼顾**：服务用熟悉的 ``GET``\ 、\ ``POST``\ 、\ ``DELETE`` 与 WebSocket 路由组织接口，只暴露一个 HTTP 地址。健康检查、负载均衡、\ ``curl`` 调试与第三方非 RLinf 客户端都可以直接通过标准 JSON 访问同一批接口。
- **拓扑自适应，零配置提速**：业务代码只管收发字典、NumPy 数组和 PyTorch tensor，不需要手动建 socket、管理共享内存或初始化 NCCL 进程组。把服务从同卡移到跨卡、独立容器或远程机器时，只需改一下 URL，客户端会自动切换到最优传输方式。
- **跨环境隔离，免 pickle 风险**：独立依赖的环境虚拟环境、不装 PyTorch 和 Ray 的轻量服务、GPU 训练 worker 之间可以用同一套接口互通，既不要求两侧依赖版本一致，也不引入 pickle 的兼容性与安全隐患。

默认 ``transport="auto"`` 模式下，客户端会根据双方实际拓扑自动选择底层通道：

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - 部署拓扑
     - 自动启用的数据通道
     - 传输方式
   * - 同机同卡 GPU
     - ``connection``\ （CUDA IPC）
     - GPU tensor 走零拷贝 CUDA IPC 句柄，同载荷中的 CPU 字段走 Unix 套接字与共享内存。
   * - 同机跨卡 / 跨机 GPU
     - ``connection``\ （CCL）
     - GPU tensor 走独立双 rank CCL 通信组（NCCL / RCCL / MCCL / KCCL / BCCL）。
   * - 同机 CPU
     - ``connection``\ （UDS + SHM）
     - 小消息走 Unix 域套接字内联帧，大 tensor 自动切 POSIX 共享内存零拷贝。
   * - 跨机 CPU
     - ``connection``\ （TCP 流）
     - 持久 ``TCP_NODELAY`` 连接通过分散聚集写直接发送原始 tensor 缓冲区。
   * - 无 PyTorch 环境或七层代理
     - ``ws-stream`` / ``http-frame``
     - 复用 HTTP 端口，以零 pickle 二进制帧收发数据，可选 LZ4 或 Zstd 压缩。
   * - 外部 HTTP 服务或 ``curl``
     - ``http-json``
     - 标准 ``application/json``\ ，无需接入 RLinf 客户端。

服务端与客户端用法
------------------

下面的例子在 ``HTTPServer`` 上注册一个 ``/echo`` 接口，并用 ``HTTPClient`` 发送包含 PyTorch tensor 的字典。业务代码不需要指定底层通道，客户端会在首次请求时自动协商最优传输：

.. code-block:: python

   import asyncio
   import torch
   from rlinf.scheduler import HTTPClient, HTTPServer


   async def main() -> None:
       server = HTTPServer()

       @server.post("/echo")
       def echo(data):
           return {"step": data["step"], "obs": data["obs"] + 1.0}

       async with server:
           async with HTTPClient(server.url) as client:
               reply = await client.post(
                   "/echo", {"step": 1, "obs": torch.zeros((256, 256))}
               )
               print(client.transport, reply["obs"].shape)


   asyncio.run(main())

``get``\ 、\ ``post``\ 、\ ``delete`` 和 ``websocket`` 路由同时支持装饰器与直接调用，同步和异步处理函数都能直接注册。同步代码可以通过 ``client.sync()`` 使用完全一致的请求方法。

同一个 ``/echo`` 接口同时兼容外部 JSON 请求，用 ``curl`` 发 JSON 即可直接拿到 JSON 结果。在 Ray 集群的 worker 中，调用 ``self.create_http_server(name, register=True)`` 会把服务地址自动登记到集群连接管理器，其他 worker 用 ``self.connect_http_server(name)`` 按名称就能连接，worker 退出时资源自动回收。

如需免 pickle 收发自定义 dataclass，在两端分别调用 ``server.register_type(MyClass)`` 与 ``client.register_type(MyClass)`` 注册类型即可。

自动传输协商与双面路由
----------------------

客户端在 ``transport="auto"`` 模式下发起首次请求时，先通过一次轻量 HTTP 握手与服务端交换主机标识、命名空间和加速卡信息，据此决定后续全部请求的传输通道。

只要两端都具备 PyTorch 且网络直通，握手后会建立一条独立的双 rank 连接，底层与 RLinf 集群 worker 通信共用同一套双面传输底座。

同一个嵌套字典、列表或 dataclass 里同时包含 CPU 数据和 GPU tensor 时，发送端一次拆分、双面并行：CPU tensor 和 NumPy 数组走 CPU 数据面（同机用 Unix 域套接字加共享内存，跨机用持久 TCP 流），GPU tensor 按物理 GPU UUID 路由（同卡走 CUDA IPC，跨卡或跨机走独立 CCL 通信组）。载荷只包含 CPU 数据时，整个过程不会初始化 CUDA 或加速卡数据面。

若任意一端运行在未安装 PyTorch 的轻量环境中，或经过七层代理只能访问 HTTP 端口，客户端会自动停留在同一 HTTP 端口上，采用持久二进制 WebSocket（\ ``ws-stream``\ ）或二进制 HTTP 帧（\ ``http-frame``\ ，支持 LZ4 / Zstd 压缩）；对接普通外部服务时则自然回退为标准 JSON。客户端异常崩溃时，服务端会在本地立即回收该客户端对应的套接字、共享内存与 CCL 通信组，不影响其他正常客户端。

实测性能
--------

由于数据面完全绕开了 JSON 序列化、base64 编码与 pickle，同样一套 HTTP 接口的往返延迟可以降低一到两个数量级。在双节点 NVIDIA A100-SXM4-80GB 上实测 16 MB 载荷（单次往返 8 个 tensor），\ ``transport="auto"`` 相比 HTTP Pickle+Base64 提速 24 倍至 211 倍，相比 HTTP JSON 提速 300 倍至 3000 倍；共用 CPU 数据面的性能也超过 PyTorch Gloo（同机 16 MB 达 Gloo 的 1.39 倍，跨机 1 KB 达 Gloo 的 1.56 倍）。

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

延伸阅读
--------

- 了解共用调度传输底座的异步队列与集群通信机制，见 :doc:`channel` 与 :doc:`collective`\ 。
- 查看 worker 上的 HTTP 生命周期接口，见 :doc:`../reference/api/worker`\ 。

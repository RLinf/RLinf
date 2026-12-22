HTTP 高性能传输
===============

训练和推理任务经常需要跨进程、跨容器或跨机器通信，例如独立虚拟环境里的仿真器、另一台机器上的模型或奖励服务，以及外部评测脚本。直接用普通 HTTP 写服务接起来很方便，也能用 ``curl`` 随时调试；但如果直接用 JSON 或 base64 编码的 pickle 传图像和 tensor，每一步都会多花几百毫秒。

RLinf 的做法是对外保持标准 HTTP，底层自动换更快的通道。服务端按普通 HTTP 写路由，只暴露一个 ``http://host:port`` 地址：外部工具照常发 JSON 访问；RLinf 客户端在首次请求时会自动探测双方的位置和硬件，切到共享内存、TCP 直连、CUDA IPC 或 NCCL 等通道，业务代码不用改。

核心特点
--------

- **对外就是一个普通 HTTP 地址**：服务端用熟悉的 ``GET``\ 、\ ``POST``\ 、\ ``DELETE`` 和 WebSocket 组织路由，只暴露一个地址。健康检查、负载均衡、\ ``curl`` 调试和第三方客户端都可以直接发 JSON 访问同一批接口。
- **自动选最快的传输方式**：代码里直接传字典、NumPy 数组和 PyTorch tensor，不用自己建 socket、管共享内存或配 NCCL。服务移到另一张卡、另一个容器或另一台机器时，只需要改一下 URL，客户端会自动切换到合适的通道。
- **大对象零 pickle，普通对象开箱即用**：tensor、NumPy 数组和常见 Python 容器直接按原始字节走共享内存、GPU 或二进制帧，不经过 pickle。如果消息里包含自定义 dataclass、\ ``msgspec.Struct`` 或其他 Python 对象，会自动兼容处理，不用提前注册类型，同条消息里的 tensor 依然走高速通道。

客户端默认使用 ``transport="auto"``\ ，会根据两端所在环境自动选择底层传输方式：

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - 运行环境
     - 传输方式
     - 数据如何传输
   * - 同机同卡 GPU
     - ``connection``\ （CUDA IPC）
     - GPU tensor 通过 CUDA IPC 直接共享显存，同条消息里的 CPU 数据走 Unix socket 和共享内存。
   * - 同机跨卡 / 跨机 GPU
     - ``connection``\ （CCL）
     - GPU tensor 直接通过 NCCL、RCCL、HCCL、MCCL、KCCL 或 BCCL 传输。
   * - 同机 CPU
     - ``connection``\ （UDS + SHM）
     - 小数据走 Unix socket，大 tensor 直接放进共享内存以减少拷贝。
   * - 跨机 CPU
     - ``connection``\ （TCP 直连）
     - 复用 TCP 长连接直接发送原始字节缓冲，不走 HTTP 文本编码。
   * - 未装 PyTorch 或经过 HTTP 代理
     - ``ws-stream`` / ``http-frame``
     - 留在同一个 HTTP 端口上，用二进制帧收发数据，可选 LZ4 或 Zstd 压缩。
   * - 外部 MessagePack HTTP 服务
     - ``http-msgpack``\ （显式指定）
     - 标准 ``application/msgpack`` 收发（任意 HTTP 模式收到 MessagePack 响应头时均自动解码）。
   * - 外部 HTTP 服务或 ``curl``
     - ``http-json``
     - 标准 ``application/json``\ ，不依赖 RLinf 客户端。

服务端与客户端用法
------------------

下面的例子在 ``HTTPServer`` 上加一个 ``/echo`` 接口，并用 ``HTTPClient`` 发送包含 PyTorch tensor 的字典。代码里不需要指定底层协议，客户端会自动选择最快的传输方式：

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

``get``\ 、\ ``post``\ 、\ ``delete`` 和 ``websocket`` 既可以用作装饰器，也可以直接调用，同步和异步处理函数都支持。同步代码可以通过 ``client.sync()`` 使用同样的请求方法。

同一个 ``/echo`` 接口也能直接接收外部的 JSON 请求并返回 JSON。在 Ray 集群里，worker 可以调用 ``self.create_http_server(name, register=True)`` 把服务按名称登记起来，其他 worker 用 ``self.connect_http_server(name)`` 按名称就能连上，worker 退出时资源会自动回收。

如何自动选择传输方式
--------------------

客户端在 ``transport="auto"`` 模式下发起首次请求时，会先发一次轻量探测请求，确认两端是否在同一台机器、有没有加速卡、能不能直接建连。

如果两端都装了 PyTorch 且网络直通，客户端会建一条专用的点对点连接（底层复用 RLinf worker 间的通信模块）。同一条消息里同时包含 CPU 数据和 GPU tensor 时，CPU tensor 和 NumPy 数组走共享内存或 TCP，GPU tensor 按所在显卡走 CUDA IPC（不支持 IPC 的硬件自动改走共享内存）或 CCL。消息里只有 CPU 数据时，整个过程不会初始化 CUDA。

如果任意一端没有安装 PyTorch，或者中间经过了只放行 HTTP 端口的代理，客户端会停留在同一个 HTTP 端口上，改用二进制 WebSocket（\ ``ws-stream``\ ）或二进制 HTTP 帧（\ ``http-frame``\ ，支持 LZ4 和 Zstd 压缩）；对接外部普通服务时，自动模式退回标准 JSON，显式选择 ``http-msgpack`` 可收发标准 MessagePack，任意 HTTP 模式收到 MessagePack 响应头时也会自动解码。客户端意外退出后，服务端会回收该客户端占用的连接、共享内存和通信组，不影响其他客户端。

实测性能
--------

tensor 和数组跳过 JSON、base64 和 pickle 后，同一个 HTTP 接口的往返延迟能降低一到两个数量级。在双节点 NVIDIA A100-SXM4-80GB 上实测 16 MB 载荷（单次往返 8 个 tensor），\ ``transport="auto"`` 相比 HTTP Pickle+Base64 快 24 倍至 211 倍，相比 HTTP JSON 快 300 倍至 3000 倍。底层 CPU 传输也快于 PyTorch Gloo（同机 16 MB 达 Gloo 的 1.39 倍，跨机 1 KB 达 Gloo 的 1.56 倍）。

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

- 了解 worker 间的异步队列和点对点通信，见 :doc:`channel` 与 :doc:`collective`\ 。
- 了解环境服务与纯 Python 沙箱如何搭建在这套传输层之上，见 :doc:`env_server`\ 。
- 查看 worker 上的 HTTP 辅助接口，见 :doc:`../reference/api/worker`\ 。

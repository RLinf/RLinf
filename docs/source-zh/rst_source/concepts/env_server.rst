环境服务与沙箱
==============

强化学习任务常常混合使用物理仿真器、真机机器人以及代码或命令行交互环境，这些环境很难共享同一套 Python 依赖，对隔离边界的要求也不一样。把所有仿真器塞进训练虚拟环境会引发依赖冲突，每次训练重新拉起仿真器会消耗大量冷启动时间，而 Agent 类任务也需要稳定的进程或容器隔离环境。

RLinf 将环境托管与训练解耦为两层核心组件：一层是搭建在 :doc:`http_transport` 之上的客户端与服务端运行时（``EnvServer`` 与 ``EnvClient``），另一层是纯 Python 实现、可插拔的 ``Sandbox`` 沙箱层。本页先说明运行时如何复用高性能 HTTP 传输层，再介绍多槽位托管、沙箱隔离层级，以及面向强化学习训练周期的租约与生命周期机制。

基于 HTTP 传输的客户端与服务端运行时
------------------------------------

无论是 GPU 并行仿真器、单实例 Python 任务，还是隔离的代码执行沙箱，都统一运行在服务端中，由上层通过客户端（或其同步封装 ``client.sync()``）驱动。

服务端直接构建在 ``rlinf.scheduler`` 的 HTTP 网关之上，复用同一套自动升级的数据面。客户端和服务端都安装了 PyTorch 时，客户端在首次请求时完成拓扑协商，自动升级为 2-rank 直连：同机 CPU 张量走共享内存，同卡 GPU 张量走 CUDA IPC，跨卡与跨机 GPU 张量走 CCL，跨机 CPU 载荷走 TCP 流。任意一侧处于不装 PyTorch 或 Ray 的轻量 Python 环境时，客户端会自动回退到零 pickle 的二进制 WebSocket 帧（``ws-stream``）；外部工具与 OpenEnv 客户端则继续以标准 JSON 访问同一组 ``http://host:port`` 路由。

下面这个最小示例直接把单个环境类作为独立库拉起服务，演示自定义方法的远程转发，以及从当前状态分叉出两个独立分支：

.. code-block:: python

   import asyncio
   from rlinf.envs import Env, EnvServer


   class CounterEnv(Env):
       def __init__(self) -> None:
           self.pos = 0

       def reset(self, *, seed=None, options=None):
           self.pos = int(seed or 0)
           return {"pos": self.pos}, {}

       def step(self, action):
           self.pos += int(action)
           return {"pos": self.pos}, float(self.pos), False, False, {}

       def jump_to(self, target: int) -> int:
           self.pos = int(target)
           return self.pos


   async def main() -> None:
       async with EnvServer(CounterEnv, num_envs=4) as server:
           async with server.client() as env:
               obs, _ = await env.reset(seed=10)
               await env.jump_to(25)
               b0, b1 = await env.fork(2)
               obs0, *_ = await b0.step(1)
               obs1, *_ = await b1.step(10)
               print(obs, obs0, obs1)
               await b0.close()
               await b1.close()


   asyncio.run(main())

直接把类或无参工厂传给 ``EnvServer`` 即可立即启动，无需预先注册名称。如果要运行安装在 ``--dir`` 下的独立虚拟环境，可以使用 ``EnvServer.from_name(...)`` 或 ``EnvServer.from_yaml(...)``。一旦目标解释器与当前 Python 不同，服务端会直接拉起子进程并把子进程地址交给客户端，父进程不代理任何数据面流量。

多槽位托管与方法转发
--------------------

具身训练常在单张 GPU 上开启多阶段流水线（``pipeline_stage_num > 1``），或在多台机器上并行部署环境分片。为每个阶段单独拉起进程会重复创建 CUDA 上下文并成倍占用显存。

服务端在单个进程内托管多个槽位（``num_slots = stage_num``），让同一张 GPU 上的所有阶段共享一个 CUDA 上下文，并把视频录制、延迟注入与数据采集 wrapper 留在服务端紧贴仿真器运行。多节点部署时，``EnvServer(..., cluster=cluster)`` 在各节点启动分片 worker，只对外暴露一个 head URL；客户端从 head 的 ``/health`` 获取全局槽位表后，用 ``client.slot(i)`` 拿到对应阶段的句柄，直接与持有该槽位的分片收发张量，head 节点不参与数据面转发。

服务启动时会扫描环境本体及其服务端 wrapper 链，把所有公开可调用方法加入白名单并通过 ``POST /rpc`` 转发。调用方可以直接在客户端上调用自定义控制方法（如重置状态 ID、更新采样概率），以 ``_`` 开头的私有方法则会被服务端以 HTTP 403 拒绝。环境数量、运行设备、静态 spec 与协作停止标记等只读元数据在建立连接时一次性缓存，读取属性不会触发隐藏的网络调用。

纯 Python 沙箱隔离层
--------------------

Agent 任务与隔离仿真器运行在 ``Sandbox`` 子类中。每个沙箱实例按三个明确阶段演进：未启动的配置蓝图（可直接跨 Ray 或 YAML 序列化）、运行中实例，以及幂等关闭状态。调用方在 Python 或顶层 YAML 的 ``sandboxes:`` 中显式指定沙箱，启动前先检查宿主机能力，缺少可执行文件、命名空间权限或容器守护进程时立即报错。

.. list-table::
   :header-rows: 1
   :widths: 22 14 26 38

   * - 沙箱类
     - 隔离级别
     - 典型场景
     - 隔离机制
   * - ``VenvSandbox``
     - L0
     - 具身仿真器、可信 Python 环境
     - 独立 ``--dir`` 虚拟环境与工作目录
   * - ``ProcessSandbox``
     - L0
     - 多进程仿真器、进程重启式显存卸载
     - 子进程 worker 组，支持并行分发汇总 RPC 与状态快照重启卸载
   * - ``NonoSandbox``
     - L1
     - 代码执行与命令行任务
     - 操作系统能力沙箱（Linux Landlock、macOS Seatbelt）
   * - ``BwrapSandbox``
     - L1
     - 不可信脚本与文件操作任务
     - 基于 ``bubblewrap`` 的 Linux 用户、挂载与网络命名空间
   * - ``ContainerSandbox``
     - L2
     - SWE-bench 与自定义 OCI 镜像
     - 原生 ``docker`` / ``podman`` 命令执行，宿主机绑定挂载 ``/workspace`` 读写文件

所有内置沙箱都用纯 Python 实现。容器沙箱直接调用宿主机上的 ``docker`` 或 ``podman`` 执行命令与暂停恢复，文件读写直接操作宿主机挂载的 ``/workspace`` 目录，并在工作区根目录做路径越界校验。

租约、失败回滚与训练周期协同
----------------------------

每个客户端持有一个独立租约。服务端用同一把容量锁统一管理动态 ``reset()`` 分配与指定槽位 ``slot(i)`` 占用，消除批量请求与单槽请求之间的死锁，并保证初始化失败或非法参数请求立即回滚所有已占槽位，避免残留锁定。

客户端持有租约期间自动发送轻量心跳，关闭时立即发送 ``POST /release`` 归还槽位，常驻服务端可马上被下一次训练复用。如果客户端异常退出，服务端会在租约超时后自动回收槽位；对于标记了 ``physical = True`` 的真机环境，回收前会自动触发 ``hold()`` 让机械臂进入安全保持状态。

面对强化学习 rollout 与参数更新交替运行的节奏，客户端提供四组生命周期控制原语：

- ``pause()`` 与 ``resume()`` 在更新阶段触发 GPU 仿真器 offload 或容器暂停，在下一轮 rollout 前快速恢复。
- ``prefetch()`` 提前预热备用沙箱槽位，隐藏冷启动开销。
- ``fork(n)`` 通过状态复制或工作区写时复制（CoW）从当前状态克隆出 ``n`` 个独立客户端句柄，支持组内多分支与递归分叉。
- ``cancel_group(group_id)`` 一次性释放某个 rollout 分组下的全部租约，不影响其他分组继续执行。

延伸阅读
--------

- 了解底层零 pickle 数据面与自动 SHM、IPC 与 CCL 升级机制，见 :doc:`http_transport`。
- 查看如何按目录隔离安装环境、编写 ``sandboxes:`` 配置与运行常驻服务，见 :doc:`../guides/env_server`。
- 需要接入自定义环境类、外部沙箱后端或 OpenEnv 服务，见 :doc:`../extending/env_server`。

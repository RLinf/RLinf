环境池与沙箱
============

RLinf 的环境层为具身仿真器和 Agent 沙箱提供统一的环境池接口、隔离安装目录和常驻 HTTP 预热服务。环境既可以嵌入训练 worker 运行，也可以分布到 Ray 集群，或者作为独立 Python 库直接调用。

统一承载向量仿真与异步会话
--------------------------

具身 RL 通常以同步节拍并行推进成百上千个物理仿真环境；Agent RL 则按需租用独立沙箱、执行命令或工具调用，并在多分支 rollout 时分叉工作区。两类负载如果各建一套栈，生命周期、扩缩容和安装逻辑就会重复维护。

RLinf 用统一环境池（EnvPool）承载这两类负载。每个环境用清单（EnvManifest）声明交互模式（\ ``"vector"`` 或 ``"session"``\ ）、默认沙箱后端及资源配额。内置具身仿真器默认使用向量模式，所有环境 worker 都通过同一环境池驱动环境。

本地使用同步视图（\ ``pool.sync()``\ ）运行具身仿真器时，环境池直接在调用线程完成初始化与步进，保留 GPU、EGL、MuJoCo 和 ROS 依赖的线程本地上下文，不引入额外事件循环切换。连接远端 ``endpoint`` 时走二进制 HTTP 传输，运行会话类环境时按并发租约分配沙箱。

作为独立 Python 库调用
----------------------

下面这段代码展示如何租用一个沙箱会话、写入文件、执行命令，并从当前状态分叉出两个独立子工作区：

.. code-block:: python

   import asyncio
   from rlinf.envs import EnvPool, VenvSandbox


   async def main() -> None:
       async with EnvPool("python_sandbox", num_envs=4, sandbox=VenvSandbox()) as pool:
           async with await pool.acquire(task={"id": "demo"}) as session:
               await session.put_file("hello.txt", b"world")
               result = await session.step({"cmd": "cat hello.txt"})
               print(result.observation["stdout"])

               children = await session.fork(2)
               for child in children:
                   await child.close()


   asyncio.run(main())

调用方只面对环境池与会话句柄。把 ``sandbox`` 参数从 VenvSandbox 换成 ContainerSandbox，或传入 ``endpoint="http://127.0.0.1:19190"`` 连接远端预热服务，业务循环一行代码都不用改。

沙箱与容器内守护进程
--------------------

不同任务对安全边界和启动开销的要求不同。RLinf 把每种隔离后端建模为强类型的 Sandbox 类（VenvSandbox、NonoSandbox、BwrapSandbox、ContainerSandbox），同一对象既表示启动前的配置蓝图，也负责运行期的命令执行与文件读写。既可以用异步上下文管理器直接拉起单个沙箱，也可以把未启动的沙箱实例传给 EnvPool；在 YAML 里，顶层 ``sandboxes:`` 声明具名沙箱，``env.train.sandbox`` 按名称引用。启动时会校验宿主机能力，不满足时直接报错，不会静默降级到更弱的隔离级别。

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - 沙箱类型
     - 隔离边界
     - 典型场景
   * - ``venv``
     - 子进程与独立目录
     - 本地调试、CPU 仿真器、轻量 Python 沙箱
   * - ``nono``
     - 操作系统内核沙箱（Landlock / Seatbelt）
     - Linux / macOS 低开销代码执行隔离
   * - ``bwrap``
     - Linux user 与 mount 命名空间
     - 无需容器守护进程的文件系统隔离
   * - ``container``
     - Docker / Podman 容器（默认禁用网络）
     - Agent 任务所需的完整进程、文件系统与网络隔离

容器场景下，RLinf 会把轻量级 Rust 守护进程 ``rlinf-envd``\ （宿主机安装了 Linux musl 目标时静态编译，否则按宿主环境链接）以只读方式挂载进任意现成镜像。守护进程经 Unix 套接字执行命令、传输文件和重置工作区，容器内无需预装 Python 环境。会话调用 ``fork(n)`` 时，沙箱用写时复制克隆工作区（优先 reflink，不支持时退化为完整复制），保证各分支互不污染父状态。

常驻预热服务与跨机分发
----------------------

需要跨多次训练复用已初始化的仿真器时，常驻环境服务（EnvServer）将环境池暴露为标准 HTTP 服务，直接读取现有 Hydra 训练 YAML 中的环境配置段。外部普通 HTTP 客户端可以直接发 JSON 请求交互，RLinf 客户端则会自动协商更快的数据面传输。

单机资源不足时，将 RLinf ``Cluster`` 传入环境池，环境池会用 Ray worker 把槽位分布到多个节点，调用接口保持不变。

延伸阅读
--------

- 按步骤安装隔离环境并启动预热服务，见 :doc:`../guides/env_pool`\ 。
- 了解预热服务如何在标准 HTTP 端口上实现零 pickle 高性能传输，见 :doc:`http_transport`\ 。
- 注册外部自定义环境或开发自定义沙箱，见 :doc:`../extending/env_pool`\ 。

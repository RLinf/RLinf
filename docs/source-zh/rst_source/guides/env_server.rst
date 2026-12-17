隔离安装与常驻环境服务
======================

需要把模拟器依赖放进独立虚拟环境、在操作系统或容器沙箱中运行 Agent 任务，或者把冷启动较慢的模拟器常驻在 HTTP 地址后面供多轮训练复用时，按本指南操作。配置完成后，训练任务可直接挂载常驻服务，省去重复启动模拟器的等待，张量数据依然通过共享内存、CUDA IPC、TCP 或 CCL 传输。

开始前请先安装 ``rlinf-cli``\ （见 :doc:`../start/installation`\ ）；想了解运行时架构、沙箱隔离层级与租约机制，见 :doc:`../concepts/env_server`。

安装与检查隔离环境
------------------

所有隔离环境、独立虚拟环境与注册表文件都存放在显式指定的 ``--dir`` 根目录（默认为 ``./.rlinf``）下。

1. 用内置环境名，或包含 ``manifest.yaml``、``openenv.yaml`` 的目录路径安装环境：

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox venv --dir ./.rlinf

   加上 ``--dry-run`` 可只预览安装计划而不写盘，加上 ``--use-mirror`` 可使用国内 PyPI 镜像源。安装完成前，安装程序会自动拉起沙箱完成自检。

2. 检查宿主机沙箱支持情况，并列出所有可用环境（含内置、已注册与已安装环境）：

   .. code-block:: bash

      rlinf env doctor python_sandbox --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. 不再需要时清理已安装的环境：

   .. code-block:: bash

      rlinf env remove python_sandbox --dir ./.rlinf

在 YAML 中配置沙箱
------------------

在配置顶层的 ``sandboxes:`` 下定义具名沙箱，再在 ``env.train.sandbox`` 或 ``env.eval.sandbox`` 中按名称引用（单次训练混合多个隔离模拟器见 :doc:`hetero_envs`\ ）。RLinf 会在启动 worker 前校验沙箱名称与资源参数。

.. code-block:: yaml

   sandboxes:
     sim:
       type: venv
     dev:
       type: container
       image: "python:3.11-slim"
       cpu: 4
       memory_mb: 8192
       warm_size: 4  # 预热备用容器数

   env:
     train:
       env_type: maniskill
       total_num_envs: 64
       sandbox: sim
       dir: ./.rlinf

如果要连接已有的常驻服务，将 ``env.train.endpoint``\ （或 ``env.eval.endpoint``\ ）设为服务地址。在低带宽跨机链路上，可将 ``env.train.transport_compression`` 设为 ``lz4`` 或 ``zstd`` 开启压缩。

启动常驻环境服务
----------------

既可以按训练或评测 YAML 在单机启动常驻服务，也可以加上 ``--cluster`` 在已有 Ray 集群上启动多分片服务并对外暴露单个 head 地址：

.. code-block:: bash

   # 单机常驻环境服务
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # 多节点 Ray 集群服务（单入口 head 地址）
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

随后启动训练并指向该地址。单机服务对应 1 个环境 worker，需设置 ``cluster.component_placement.env=0``\ （多机训练请用 ``--cluster`` 启动服务）：

.. code-block:: bash

   rlinf train examples/embodiment/config/maniskill_ppo_openvla.yaml \
       cluster.component_placement.env=0 \
       +env.train.endpoint=http://127.0.0.1:8000

以两台机器、``pipeline_stage_num: 2`` 为例，各进程分工与数据路径如下：

.. list-table::
   :header-rows: 1
   :widths: 22 26 22 30

   * - 进程
     - 职责
     - 全局实例索引
     - 数据路径
   * - Head（``:8000``）
     - 服务发现与实例表
     - 广播 0–3
     - 仅负责服务发现，不转发张量数据
   * - 分片 0（节点 0）
     - 单 GPU 进程托管阶段 0 与 1
     - 0、1
     - 通过 CUDA IPC / SHM / CCL 直连环境 worker rank 0
   * - 分片 1（节点 1）
     - 单 GPU 进程托管阶段 0 与 1
     - 2、3
     - 通过 CUDA IPC / SHM / CCL 直连环境 worker rank 1

在 Python 中直接启动与连接
--------------------------

独立 Python 脚本可以直接托管本地服务或连接已有常驻地址，在不安装 PyTorch 或 Ray 的轻量环境中同样适用：

.. code-block:: python

   from rlinf.envs import EnvClient, VenvSandbox

   with EnvClient.launch(
       "python_sandbox",
       num_envs=4,
       dir="./.rlinf",
       sandbox=VenvSandbox(),
   ).sync() as env:
       env.reset()
       env.put_file("hello.py", b"print(6 * 7)\n")
       result = env.exec(["python3", "hello.py"])
       print(result.stdout.strip())  # 42

   # 连接已运行的常驻服务：
   # with EnvClient("http://127.0.0.1:8000").sync() as env: ...

离开 ``with`` 代码块时，客户端会自动归还租约并关闭托管服务。

注意事项
--------

.. warning::

   同一次运行同时开启训练与评测时，不要复用顶层的 ``env.endpoint``。请分别配置 ``env.train.endpoint`` 与 ``env.eval.endpoint``，避免训练与评测租约争抢同一批环境实例。

具身训练在正常结束或异常退出时都会主动关闭环境 worker，常驻服务的环境实例会立即归还。如果客户端进程被 ``SIGKILL`` 强杀，服务端会在租约超时后（默认 120 秒）自动回收实例。

相关页面
--------

- 查看架构设计、隔离层级与租约机制，见 :doc:`../concepts/env_server`。
- 查看传输通道协商与跨机性能数据，见 :doc:`../concepts/http_transport`。
- 查看如何新增 Python 任务、模拟器或接入 OpenEnv 服务，见 :doc:`../extending/new_env`。
- 查看如何实现自定义沙箱后端，见 :doc:`../extending/new_sandbox`。

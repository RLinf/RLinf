隔离安装与常驻环境服务
======================

需要把仿真器依赖放进独立虚拟环境、在操作系统或容器沙箱里运行 Agent 任务，或者把冷启动慢的重型仿真器常驻在一个 HTTP 地址后面跨多轮训练复用时，按本指南配置。配置完成后，训练任务直接挂载到常驻服务，免去重复拉起仿真器的等待，张量数据依然通过共享内存、CUDA IPC、TCP 或 CCL 高速传输。

开始前请先安装 ``rlinf-cli``\ （见 :doc:`../start/installation`\ ）；如果想了解底层架构与租约机制，先阅读 :doc:`../concepts/env_server`。

在统一目录中隔离安装与检查环境
------------------------------

所有隔离环境、独立虚拟环境与注册表文件都存放在显式指定的 ``--dir`` 根目录（默认为 ``./.rlinf``）下。

1. 用内置环境名，或包含 ``manifest.yaml``、``openenv.yaml`` 的目录路径安装环境：

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox venv --dir ./.rlinf

   加上 ``--dry-run`` 可只预览安装计划而不写盘，加上 ``--use-mirror`` 可使用国内 PyPI 镜像源。更新 ``registry.json`` 前，安装程序会自动拉起沙箱并校验其可正常运行。

2. 检查宿主机沙箱支持情况，并列出所有可用环境（含内置、已注册与已安装环境）：

   .. code-block:: bash

      rlinf env doctor python_sandbox --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. 不再需要时清理已安装的环境槽位：

   .. code-block:: bash

      rlinf env remove python_sandbox --dir ./.rlinf

在 YAML 中声明沙箱配置
----------------------

在配置文件顶层的 ``sandboxes:`` 下定义具名沙箱，再在 ``env.train.sandbox`` 或 ``env.eval.sandbox`` 中按名称引用。配置校验阶段会自动检查名称、资源参数与合法性。

.. code-block:: yaml

   sandboxes:
     sim:
       type: venv
     dev:
       type: container
       image: "python:3.11-slim"
       cpu: 4
       memory_mb: 8192
       warm_size: 4

   env:
     train:
       env_type: maniskill
       total_num_envs: 64
       sandbox: sim
       dir: ./.rlinf

需要连接已经启动的常驻服务而不是让 worker 自动拉起时，将 ``env.train.endpoint``\ （或 ``env.eval.endpoint``\ ）设为服务地址即可。在低带宽跨机链路上，可将 ``env.train.transport_compression`` 设为 ``lz4`` 或 ``zstd`` 压缩二进制帧。

启动常驻环境服务
----------------

既可以直接按训练或评测 YAML 在单机启动常驻服务，也可以加上 ``--cluster`` 在已有 Ray 集群上启动多分片服务并对外暴露单个 head URL：

.. code-block:: bash

   # 单机常驻环境服务（为单个 env rank 托管 pipeline_stage_num 个槽位）
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # 多节点 Ray 集群服务（单入口发现，数据面直连分片）
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

随后启动训练并指向该 URL（单机服务对应 1 个环境 worker，用 ``cluster.component_placement.env=0`` 对齐槽位数量；多机集群请配合 ``--cluster``）：

.. code-block:: bash

   rlinf train examples/embodiment/config/maniskill_ppo_openvla.yaml \
       cluster.component_placement.env=0 \
       +env.train.endpoint=http://127.0.0.1:8000

以两台机器、``pipeline_stage_num: 2`` 为例，各进程分工与数据面路径如下：

.. list-table::
   :header-rows: 1
   :widths: 22 26 22 30

   * - 进程
     - 职责
     - 全局槽位
     - 数据面路径
   * - Head（``:8000``）
     - 提供 ``GET /health`` 发现
     - 广播 0..3 槽位表
     - 仅控制面发现，不代理张量流量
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

也可以在独立 Python 脚本中托管本地服务或直连常驻地址（当前解释器下进程内零拷贝运行，指定独立虚拟环境目录时自动拉起子进程），不安装 PyTorch 或 Ray 同样可以运行：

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

离开 ``with`` 代码块时，客户端会自动归还租约并关闭托管服务。

注意事项
--------

.. warning::

   同一次运行同时开启训练与评测时，不要复用顶层的 ``env.endpoint``。请分别配置 ``env.train.endpoint`` 与 ``env.eval.endpoint``，避免训练与评测租约争抢同一批槽位。

- 具身训练在正常结束或异常退出时都会主动关闭环境 worker，常驻服务的槽位会立即归还。若客户端进程被 ``SIGKILL`` 强杀，服务端会在租约超时后（默认 120 秒）自动回收槽位。
- 单机运行 ``rlinf env serve`` 时，如果 ``<dir>/envs/<name>/bin/python`` 存在独立解释器，CLI 会直接原地切换至该解释器运行，不额外保留父进程转发流量。

相关页面
--------

- 查看架构设计、租约模型与生命周期原语，见 :doc:`../concepts/env_server`。
- 查看零 pickle 传输协商与跨机性能数据，见 :doc:`../concepts/http_transport`。
- 查看如何开发自定义环境或沙箱后端，见 :doc:`../extending/env_server`。

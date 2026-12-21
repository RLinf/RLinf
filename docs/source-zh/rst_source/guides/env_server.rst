隔离安装与常驻环境服务
======================

在以下场景按本指南配置环境：把模拟器放进独立 Python 虚拟环境、把非线程安全环境隔离到子进程、在沙箱中运行 Agent 任务，或常驻冷启动较慢的模拟器供多轮训练复用。连接常驻服务后，训练无需重复冷启动，张量仍通过共享内存、CUDA IPC、TCP 或 CCL 传输。

开始前请先安装 ``rlinf-cli``\ （见 :doc:`../start/installation`\ ）；原理解释见 :doc:`../concepts/env_server`。

安装与检查隔离环境
------------------

隔离安装的虚拟环境和注册表文件默认存放在 ``./.rlinf``，可用 ``--dir`` 指定其他目录。

1. 用内置环境名，或包含 ``manifest.yaml`` 或 ``openenv.yaml`` 的目录路径安装环境：

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox local --dir ./.rlinf

   安装无需沙箱的普通 Python 环境或模拟器时，省略 ``--sandbox`` 即可。加上 ``--dry-run`` 仅预览计划不写盘，加上 ``--use-mirror`` 使用国内 PyPI 镜像源。

2. 检查宿主机沙箱支持情况，并列出所有可用环境（含内置、已注册与已安装环境）：

   .. code-block:: bash

      rlinf env doctor python_sandbox --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. 移除已安装的环境：

   .. code-block:: bash

      rlinf env remove python_sandbox --dir ./.rlinf

在 YAML 中配置运行环境与沙箱
----------------------------

在训练或评测环境配置下，设置 ``python`` 或 ``dir`` 可在独立虚拟环境中启动服务。将 ``process`` 设为 ``true`` 可开启默认子进程隔离，也可直接配置线程上限、绑核、RPC 超时和卸载模式；内部已经启动多进程 worker 的模拟器会直接继承这些参数，不会额外嵌套子进程。

需要为每次活跃任务会话提供工作区或容器沙箱时，在顶层 ``sandboxes`` 下声明，再用 ``sandbox`` 按名称引用（多模拟器混合训练见 :doc:`hetero_envs`\ ）：

.. code-block:: yaml

   sandboxes:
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
       python: /opt/venv/maniskill/bin/python
       process:
         num_threads: 4
         cpu_affinity: [0, 1, 2, 3]
     eval:
       env_type: swe_bench
       total_num_envs: 8
       sandbox: dev

如果要连接已有的常驻服务，将 ``env.train.endpoint``\ （或 ``env.eval.endpoint``\ ）设为服务地址。在低带宽跨机链路上，可将 ``env.train.transport_compression`` 设为 ``lz4`` 或 ``zstd`` 开启压缩。

启动常驻环境服务
----------------

既可以按训练或评测 YAML 在单机启动常驻服务，也可以加上 ``--cluster`` 在已有 Ray 集群上启动多分片服务并对外暴露单个 head 地址：

.. code-block:: bash

   # 单机常驻环境服务
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # 多节点 Ray 集群服务（单入口 head 地址）
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

启动训练并指向该地址。单机服务对应 1 个 env worker，需设置 ``cluster.component_placement.env=0``：

.. code-block:: bash

   rlinf train examples/embodiment/config/maniskill_ppo_openvla.yaml \
       cluster.component_placement.env=0 \
       +env.train.endpoint=http://127.0.0.1:8000

使用 ``--cluster`` 部署在两台机器上且 ``pipeline_stage_num: 2`` 时，各进程分工如下：

.. list-table::
   :header-rows: 1
   :widths: 22 26 22 30

   * - 进程
     - 职责
     - 全局实例索引
     - 数据路径
   * - Head（``:8000``）
     - 服务发现与实例表
     - 提供 0–3
     - 仅负责服务发现，不转发张量数据
   * - 分片 0（节点 0）
     - 单 GPU 进程托管阶段 0 与 1
     - 0、1
     - 通过 CUDA IPC、共享内存或 CCL 直连 env worker 0
   * - 分片 1（节点 1）
     - 单 GPU 进程托管阶段 0 与 1
     - 2、3
     - 通过 CUDA IPC、共享内存或 CCL 直连 env worker 1

在 Python 中直接启动与连接
--------------------------

独立 Python 脚本可以直接拉起本地环境服务或连接已有常驻服务，没有安装 PyTorch 或 Ray 也能运行：

.. code-block:: python

   from rlinf.envs import EnvClient, LocalSandbox

   with EnvClient.launch(
       "python_sandbox",
       num_envs=4,
       dir="./.rlinf",
       sandbox=LocalSandbox(),
   ).sync() as env:
       env.reset()
       env.put_file("hello.py", b"print(6 * 7)\n")
       result = env.exec(["python3", "hello.py"])
       print(result.stdout.strip())  # 42

离开 ``with`` 代码块时，客户端自动释放占用的实例并关闭托管服务。需要独立虚拟环境时传入 ``python=...``，需要子进程隔离时传入 ``process=True`` 或进程配置字典；连接已有常驻服务则直接调用 ``EnvClient("http://127.0.0.1:8000")``。需要把单场景 Python 环境扩展到多进程并行时，见 :doc:`../extending/new_env`。

注意事项
--------

.. warning::

   同一次运行同时开启训练与评测时，不要复用顶层的 ``env.endpoint``。请分别配置 ``env.train.endpoint`` 与 ``env.eval.endpoint``，避免训练与评测客户端争抢同一批环境实例。

具身训练在正常结束或异常退出时都会关闭 env worker，常驻服务的实例会立即归还。客户端进程被 ``SIGKILL`` 强杀后，服务端会在空闲超时（默认 120 秒）后自动回收实例。

相关页面
--------

- 查看客户端与实例对应关系、并行模式与三层隔离机制，见 :doc:`../concepts/env_server`。
- 查看传输通道协商与跨机性能数据，见 :doc:`../concepts/http_transport`。
- 查看如何新增单实例任务、多进程 CPU 模拟器、批量 GPU 模拟器或接入 OpenEnv 服务，见 :doc:`../extending/new_env`。
- 查看如何实现自定义沙箱后端，见 :doc:`../extending/new_sandbox`。

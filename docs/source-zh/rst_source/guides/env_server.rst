环境服务与隔离部署
==================

本指南介绍如何将模拟器隔离在独立的 Python 虚拟环境中、用子进程沙箱托管线程不安全或需要卸载显存的模拟器、为不可信 Agent 任务配置工作区或容器沙箱，以及在多次训练间复用常驻 HTTP 环境服务。借助常驻服务，训练任务可以直接接入并跳过冷启动，同时张量依然通过共享内存、CUDA IPC、TCP 或 CCL 高效传输。

开始前请先安装 ``rlinf-cli``\ （参见 :doc:`../start/installation`）。关于服务端架构、并行模式与统一沙箱模型的设计说明，请参阅 :doc:`../concepts/env_server`。

安装与检查环境
--------------

``rlinf env`` 将所有隔离虚拟环境与注册元数据统一保存在 ``--dir`` 目录下（默认为 ``./.rlinf``）。

1. 按内置名称安装环境（例如 ``shell``），或传入包含 ``manifest.yaml`` / ``openenv.yaml`` 的本地目录：

   .. code-block:: bash

      rlinf env install shell --sandbox local --dir ./.rlinf

   省略 ``--sandbox`` 时将使用该环境的默认配置。可附加 ``--dry-run`` 预览安装计划而不改动磁盘，或附加 ``--use-mirror`` 使用中国大陆 PyPI 镜像源。

2. 检查宿主机沙箱支持情况，并列出所有可用环境（内置、已注册与已安装）：

   .. code-block:: bash

      rlinf env doctor shell --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. 卸载已安装的环境：

   .. code-block:: bash

      rlinf env remove shell --dir ./.rlinf

在 YAML 中配置虚拟环境与沙箱
----------------------------

在训练或评测环境配置块下设置 ``python`` 或 ``dir``，即可让环境服务运行在指定的 Python 虚拟环境中；该环境需已安装 ``rlinf``\ （通过 ``rlinf env install`` 创建的环境会自动安装而不重复拉取依赖）。

如果需要为环境启用沙箱——无论是把整个模拟器放进子进程沙箱，还是向 Agent 环境注入工作区或容器沙箱——都在顶层 ``sandboxes`` 下声明具名沙箱，并在对应环境块中通过 ``sandbox`` 引用（同一任务混合使用多个隔离环境参见 :doc:`hetero_envs`）：

.. code-block:: yaml

   sandboxes:
     sim_proc:
       type: process
       num_threads: 4
       isolate_device: true
     dev_container:
       type: container
       image: "python:3.11-slim"
       memory_mb: 8192
       warm_size: 4  # 预热的备用容器数量

   env:
     train:
       env_type: maniskill
       total_num_envs: 64
       python: /opt/venv/maniskill/bin/python
       sandbox: sim_proc
     eval:
       env_type: shell
       total_num_envs: 8
       sandbox: dev_container

配置多沙箱 Agent 任务时，在 ``sandboxes`` 下开启网络并映射端口，用 ``env.train.sandbox`` 绑定多个角色，并按需通过 ``cluster.component_placement.env`` 将环境服务调度到专用 CPU 节点组：

.. code-block:: yaml

   cluster:
     component_placement: {env: {node_group: sandbox_cpu, placement: all}}
   sandboxes:
     webapp:
       type: container
       image: "my-org/webapp:latest"
       network: true
       ports: {http: 8000}
     postgres:
       type: container
       image: "postgres:16-alpine"
       network: true
       keep_entrypoint: true
       ports: {pg: 5432}
   env:
     train:
       env_type: fullstack_task
       total_num_envs: 16
       sandbox: {app: webapp, db: postgres}

映射端口默认绑定到宿主机回环地址；若容器之间需要通过映射端口互访，请将 ``publish_host`` 设为容器可路由的地址。

.. dropdown:: 服务容器与容器内虚拟机选项（就绪探针、设备透传与后台预热）

   配置守护进程服务或容器内虚拟机（如 OSWorld Docker-in-KVM）时，保留镜像默认入口，配置 ``tcp``、``http`` 或 ``exec`` 就绪探针，按需透传宿主机设备与挂载卷，并开启后台预热以免阻塞服务启动：

   .. code-block:: yaml

      sandboxes:
        osworld_vm:
          type: container
          image: "happysixd/osworld-docker:latest"
          network: true
          keep_entrypoint: true
          ports: {api: 5000, vnc: 8006}
          devices: ["/dev/kvm"]
          volumes:
            - "/data/Ubuntu.qcow2:/System.qcow2:ro"
          tmpfs: ["/storage:rw,size=8g"]
          cap_add: ["NET_ADMIN"]
          shm_size: "2g"
          readiness_probe:
            type: http
            port: api
            path: /screenshot
          start_timeout_s: 60
      env:
        train:
          env_type: osworld
          total_num_envs: 16
          warm_size: 8
          warm_background: true
          warm_concurrency: 8
          sandbox: osworld_vm

   在未委托 cgroup v2 控制器的 Docker-in-Docker 或 rootless 集群上，可将容器沙箱的 ``enforce_resource_limits`` 设为 ``false`` 以跳过 ``--cpus``、``--memory`` 与 ``--pids-limit`` 参数。

.. dropdown:: 进阶 YAML 选项（多卡隔离、进程调优、wrapper 与压缩）

   - **单机多卡子进程**：在 ``process`` 沙箱（或环境块下的 ``process`` 配置）中设置 ``isolate_device: true``，让每个子进程只看到分配给自己的 GPU 与 EGL 设备。
   - **自带进程池的 CPU 模拟器**：LIBERO、CALVIN、RoboCasa 等已自带工作进程池，无需再套一层 ``process`` 沙箱；直接在该环境块下配置 ``process`` 选项即可调整线程上限、绑核或 RPC 超时。
   - **启动期与子进程环境变量**：解释器启动前生效的变量（如 ``PYTHONUTF8``）写在 manifest 的 ``env_vars`` 中；子进程内生效的变量写在 ``process.env_vars`` 与 ``process.cwd`` 中。
   - **服务端 wrapper**：在环境块下通过 ``wrappers`` 列表挂载有状态 wrapper（位于 ``process`` 沙箱外侧，卸载重启可保留状态；具身配置里的录像、数据采集与延迟采样块会自动转换，启用的 wrapper 会显示在启动日志与 ``client.wrappers`` 中）。
   - **跨集群带宽与受限端口**：低带宽链路可将 ``env.train.transport_compression`` 设为 ``lz4`` 或 ``zstd``；跨集群仅开放单个 HTTP 端口时，客户端会自动降级为同端口的二进制 WebSocket 流。
   - **异构多环境共训**：在 ``env.train.envs.<name>`` 下列出多个命名环境（可自由混用托管服务与外部地址），按需通过 ``cluster.component_placement.env_<name>`` 为各环境独立配置放置策略（未设置时回退到 ``env``）；单独启动其中某个环境服务时传入 ``rlinf env serve --config my_config.yaml --env-name <name>``。

批量模拟器配置（如 ``maniskill``）可直接用 ``rlinf train`` 启动；单实例 Agent 配置（如 ``shell``）可用 ``rlinf env serve --config my_config.yaml --split eval`` 启动，再通过 ``env.train.endpoint`` 或 Python 客户端连接。

运行常驻环境服务
----------------

你可以直接用任意训练或评测 YAML 启动单机常驻服务，传入逗号分隔的 ``--device`` 将子进程实例分配到多张 GPU，加上 ``--cluster`` 在 Ray 集群上启动多节点分片，或用 ``--backends`` 在无 Ray 环境下把多个独立分片聚合到同一个头节点地址：

.. code-block:: bash

   # 单节点常驻服务
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # 单节点多 GPU 常驻服务（需使用配置了 process 沙箱的多实例 YAML，例如 sandbox: sim_proc）
   rlinf env serve --config my_config.yaml --split train --device cuda:0,cuda:1 --port 8000

   # 多节点 Ray 集群常驻服务（统一头节点地址）
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

   # 无 Ray 头节点，聚合多个独立分片到统一地址
   rlinf env serve --backends http://10.0.0.1:8000 http://10.0.0.2:8000 --port 8100

头节点只负责服务发现，汇总各分片健康状态与空闲实例数；客户端直接向健康且有空闲实例的分片发送请求，分片故障时自动刷新拓扑并切换。

随后在训练命令中指向该服务地址。单节点服务只对接 1 个环境 worker，因此需同步设置 ``cluster.component_placement.env=0``：

.. code-block:: bash

   rlinf train examples/embodiment/config/maniskill_ppo_openvla.yaml \
       cluster.component_placement.env=0 \
       +env.train.endpoint=http://127.0.0.1:8000

在两节点集群且 ``pipeline_stage_num: 2`` 时，加上 ``--cluster`` 后的流量分工如下：

.. list-table::
   :header-rows: 1
   :widths: 22 26 22 30

   * - 进程
     - 职责
     - 全局实例编号
     - 数据通道
   * - 头节点（``:8000``）
     - 服务发现与实例映射
     - 对外宣告 0–3
     - 仅负责发现，不转发张量
   * - 分片 0（节点 0）
     - 在同一 GPU 进程内托管阶段 0 与 1
     - 0、1
     - 与环境 worker 0 直连 CUDA IPC、共享内存或 CCL
   * - 分片 1（节点 1）
     - 在同一 GPU 进程内托管阶段 0 与 1
     - 2、3
     - 与环境 worker 1 直连 CUDA IPC、共享内存或 CCL

从 Python 脚本直接调用
----------------------

独立 Python 脚本可以直接拉起托管服务或接入已有地址，无需安装 PyTorch 或 Ray：

.. code-block:: python

   from rlinf.envs import EnvClient, LocalSandbox

   with EnvClient.launch(
       "shell",
       num_envs=4,
       dir="./.rlinf",
       sandbox=LocalSandbox(),
   ).sync() as env:
       env.reset()
       env.put_file("hello.py", b"print(6 * 7)\n")
       result = env.exec(["python3", "hello.py"])
       print(result.stdout.strip())  # 42

退出 ``with`` 代码块时会自动释放所占用的实例并停止托管服务。``local`` 沙箱仅在会话工作目录下运行可信宿主机命令，不提供操作系统级安全隔离；执行不可信代码请改用 ``nono``、``bwrap`` 或 ``container``。

传入 ``python=...`` 可切换至独立虚拟环境，传入 ``sandbox=ProcessSandbox(num_threads=2, isolate_device=True)`` 与 ``device=["cuda:0", "cuda:1"]`` 可在子进程中按实例隔离多张 GPU，直接调用 ``EnvClient("http://127.0.0.1:8000")`` 则可连接常驻服务或服务发现头节点。在 Python 中聚合分片与手动刷新拓扑的接口见 :doc:`../reference/api/env`，编写自定义环境或将单场景 CPU 模拟器并行化见 :doc:`../extending/new_env`。

部署 Robot-Use 具身操作环境
---------------------------

RLinf 内置了两个基于工具调用的具身操作会话环境：``robot_use_libero`` 与 ``robot_use_robodojo``。二者共用统一的结构化工具接口，支持运动控制（目标位姿移动、相对位移、夹爪开合）以及经由 ``/rpc`` 提供的零步只读传感器查询（像素转三维坐标、局部放大裁剪）：

- **LIBERO（``robot_use_libero``）**：默认将每个回合隔离在常驻子进程沙箱中，避免 MuJoCo OpenGL 上下文跨线程冲突。提供前置与腕部双视角相机，不启用按组路由绑定。
- **RoboDojo（``robot_use_robodojo``）**：在服务端进程内运行而不套外层进程沙箱，并启用按组路由绑定，使同一 GRPO 组内的全部轨迹路由至同一分片。分片内共享的 cohort 进程池通过标准库 Unix 套接字管理常驻 Isaac Sim 子进程，服务端本身无需安装 Ray、PyTorch 或 Isaac Sim。提供头部与左右腕部三视角相机。

.. code-block:: python

   from rlinf.envs import EnvClient, EnvServer

   # LIBERO Robot-Use 服务（自动封装在 ProcessSandbox 中）
   libero_server = EnvServer.from_name(
       "robot_use_libero",
       num_envs=8,
       env_cfg={
           "egl_device_ids": [0, 1],
           "camera_height": 512,
           "camera_width": 512,
           "enable_depth_tools": True,
           "enable_zoom_crop": True,
       },
   )
   libero_server.start_background()
   try:
       # 使用 EnvClient 驱动单条轨迹
       with EnvClient(libero_server.url).sync() as client:
           obs, info = client.reset(
               options={"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0}
           )
           pt_3d = client.query(
               {
                   "tool": "pixel_to_3d",
                   "points": [{"camera": "agentview", "u": 500, "v": 500}],
               }
           )
           obs, reward, terminated, truncated, info = client.step(
               {"tool": "set_gripper", "state": "open"}
           )
   finally:
       libero_server.stop_background()

   # RoboDojo Robot-Use cohort 服务（独立虚拟环境 + 按组绑定的 GRPO 栅栏；
   # 每次 reset 传入 group_id 以及可选的 options["group_token"]）
   robodojo_server = EnvServer.from_name(
       "robot_use_robodojo",
       num_envs=32,
       env_cfg={
           "tasks": ["put_bottles_into_dustbin"],
           "gpu_ids": [0, 1],
           "cohorts_per_gpu": 2,
           "cohort_size": 8,
           "cohort_python": "/opt/venv/robodojo/bin/python",
           "assets_path": "/data/robodojo",
           "open_barrier_timeout_s": 300.0,
       },
   )
   robodojo_server.start_background()
   try:
       with EnvClient(robodojo_server.url).sync() as client:
           obs, info = client.reset(
               group_id="g0",
               options={
                   "task_name": "put_bottles_into_dustbin",
                   "layout_id": 0,
                   "group_size": 1,
                   "group_token": "step0-attempt0",
               },
           )
   finally:
       robodojo_server.stop_background()

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - 环境
     - 配置项
     - 说明与默认值
   * - ``robot_use_libero``
     - ``egl_device_ids``
     - 可选 EGL 设备 ID 列表（或逗号分隔字符串）；启用 ``MUJOCO_GL=egl`` 且未显式设置 EGL 设备环境变量时，按 worker 轮询分配。
   * - ``robot_use_libero``
     - ``camera_height`` / ``camera_width``
     - RGB-D 渲染分辨率（默认 ``512`` x ``512``）。
   * - ``robot_use_libero``
     - ``reset_gripper_open`` / ``num_steps_wait`` / ``seed``
     - 回合重置稳定化选项（默认 ``True``、``10`` 与 ``7``）。
   * - ``robot_use_libero``
     - ``enable_depth_tools`` / ``enable_zoom_crop`` / ``overlay_coord_ruler``
     - 控制 ``pixel_to_3d`` 深度渲染、``zoom_crop`` 局部放大与坐标标尺叠加开关（均默认 ``True``）。
   * - ``robot_use_libero``
     - ``reset(options=...)``
     - 必选 ``task_suite_name``、``task_id`` 与 ``trial_id``\ （可选 ``source_suite`` 与 ``instruction``）。
   * - ``robot_use_robodojo``
     - ``tasks``
     - 必选任务名列表（或逗号分隔字符串），例如 ``["put_bottles_into_dustbin"]``。
   * - ``robot_use_robodojo``
     - ``gpu_ids`` / ``cohorts_per_gpu`` / ``cohort_size``
     - GPU 与 cohort 分布（默认 ``[0]``、``4`` 与 ``8``；总 cohort 数须不少于任务数）。
   * - ``robot_use_robodojo``
     - ``cohort_python``
     - 独立 RoboDojo / Isaac Sim 虚拟环境的 Python 路径或命令名（支持 ``~`` 展开与 ``PATH`` 查找；兼容别名 ``python_interpreter_path``），默认使用当前 Python 解释器。
   * - ``robot_use_robodojo``
     - ``assets_path`` / ``source_root``
     - RoboDojo 资产根目录（``Assets/`` 的父目录，默认回退到 ``ROBODOJO_ASSETS_ROOT``）与可选源码根目录（回退到 ``ROBODOJO_SOURCE_ROOT``）。
   * - ``robot_use_robodojo``
     - ``task_cohort_counts`` / ``task_layouts`` / ``seeds_path``
     - 可选按任务分配 cohort 数量的映射（须覆盖全部已配置任务且总和等于总 cohort 数），以及用于不稳定场景重试的有效布局种子表。
   * - ``robot_use_robodojo``
     - ``open_barrier_timeout_s`` / ``startup_timeout_s`` / ``request_timeout_s``
     - 同组开局栅栏等待超时（默认继承 ``request_timeout_s``）、cohort 冷启动超时与单次 RPC 超时（单位秒，默认 ``300.0``）。
   * - ``robot_use_robodojo``
     - ``curobo_cuda_graph`` / ``png_compress_level``
     - 可选 cuRobo CUDA 图开关（``None`` 保持默认，``False`` 使用 eager IK）与 PNG 压缩级别（默认 ``1``）。
   * - ``robot_use_robodojo``
     - ``reset(options=...)``
     - 支持 ``task_name``、``layout_id``\ （或 ``seed``）、``group_id``、``group_size``\ （须位于 ``1`` 至 ``cohort_size`` 之间）、用于同组中止后迟到轨迹立即失败的可选 ``group_token``，以及 ``open_barrier_timeout_s``。

.. note::

   **前置依赖**：LIBERO 需安装 ``libero`` 及其任务数据集（参见 :doc:`../examples/embodied/libero`）；RoboDojo 需具备 NVIDIA CUDA GPU、在 ``ROBODOJO_ASSETS_ROOT`` 下准备好场景资产，并通过 ``cohort_python`` 指向独立的 Isaac Sim 虚拟环境（参见 :doc:`../examples/embodied/robodojo`）。

注意事项
--------

.. warning::

   同时开启训练与评测时，切勿共用顶层 ``env.endpoint``。请分别配置 ``env.train.endpoint`` 与 ``env.eval.endpoint``，避免训练和评测客户端争抢同一批托管实例。

训练进程正常结束或异常退出时都会主动关闭环境 worker，并立即释放常驻服务上的实例。常驻服务默认不会自动回收空闲实例；若需在客户端崩溃或强杀后自动回收，请通过 ``rlinf env serve --idle-timeout <秒数>``、``EnvServer(..., idle_timeout_s=...)`` 或服务端 YAML 中的 ``env.<split>.idle_timeout_s`` 设置空闲超时。

延伸阅读
--------

- :doc:`../concepts/env_server`：客户端与托管实例模型、并行模式及统一沙箱边界。
- :doc:`../concepts/http_transport`：传输协商机制与跨节点性能基准。
- :doc:`../extending/new_env`：开发 Agent 环境（工具、沙箱、MCP）或批量模拟器。
- :doc:`../extending/new_sandbox`：实现自定义沙箱隔离后端。

Profiling 性能剖析
==================

RLinf 提供多种互补的性能分析工具，面向不同层次：

- **GPU Profiling**\ （``cluster.profiling``）：对\ *单个*\ worker 进程的低层系统级 profiling。它用特定后端的 profiler（``nsys``、``rocprof-sys`` 或 ``xprofiler``）包装指定的 worker group，采集加速器 kernel、显存流量、NVTX range 和 CPU 活动，用于查看单个设备或进程逐个 kernel 的执行情况。
- **PyTorch Profiler**\ （``use_profiler`` + ``profiler``）：在进程内采集 CPU、CUDA 与昇腾 NPU 的逐算子 trace，Megatron、FSDP 与 HF rollout 共用一套配置与输出约定。只记录指定的几个 step，用于回答“这一步的算子和 AI Core 指标是什么样？”。见下文 `PyTorch Profiler`_。
- **Tracing**\ （``cluster.tracer``）：\ *跨所有 worker 和 runner*\ 的 RLinf 自身计时区间的高层时间线——step、阶段，以及生成、训练与环境交互等 worker RPC。开销极低，用于回答“各 worker 的阶段如何重叠、关键路径在哪？”。见下文 `Tracing`_。
- **硬件指标**\ （``cluster.hardware_stats``）：每个计算 worker 在后台采样设备负载：昇腾 NPU 上的 AI Core 利用率，以及各后端的显存占用率；按训练步聚合到 ``hw/`` 指标命名空间。用于回答“每一步里计算卡有多忙？”，见下文 `硬件指标统计`_。
- **进程指标**\ （``runner.perf_monitor``）：按训练步记录 FSDP 与 SFT actor、Reasoning actor 与 PPO critic、HF rollout 与 env worker 的 CPU 时间、平均核数、内存和 allocator 占用。见下文 `进程指标`_。

这些工具相互独立，可以同时开启。本页其余部分依次介绍 GPU Profiling、PyTorch Profiler、Tracing、硬件指标与进程指标。

RLinf 支持使用特定 profiling 工具包装指定的 worker group。通过必填字段 ``backend`` 来选择后端：

- ``nsight`` — NVIDIA Nsight Systems（``nsys profile``）
- ``rocprof_sys`` — AMD ROCm Systems Profiler（``rocprof-sys-python``）
- ``xprofiler`` — 昆仑芯 XProfiler（``xprofiler``）

所有后端共享相同的公共字段（``enabled``、``worker_groups``、``steps``、``output_dir``）。后端专属选项各自独立。


如何启用
------------------------------

在 YAML 的 ``defaults`` 中引入 profiling 预设：

.. code-block:: yaml

   defaults:
     - hybrid_engines/fsdp@actor.fsdp_config
     - weight_syncer/patch_syncer@weight_syncer
     - profile/default@cluster.profiling

对应的配置文件是 ``examples/embodiment/config/profile/default.yaml``。如需切换后端，在主 YAML 或 Hydra CLI 中覆盖 ``cluster.profiling.backend`` 即可（详见下方各后端专属章节）。


公共字段
------------------------------

以下字段适用于所有 profiling 后端：

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - 字段
     - 默认值
     - 说明
   * - ``backend``
     - *（必填）*
     - 后端标识：``"nsight"``、``"rocprof_sys"`` 或 ``"xprofiler"``。
   * - ``enabled``
     - ``true``
     - 总开关。设置为 ``false`` 可临时关闭，无需删除配置。
   * - ``worker_groups``
     - ``null``
     - 需要 profile 的 worker group 名称列表。``null`` 表示不 profile 任何 worker。
   * - ``steps``
     - ``null``
     - 限定 profiling 的训练 step 索引。``null`` 表示覆盖整个 worker 生命周期。
   * - ``output_dir``
     - *（自动推导）*
     - 输出目录。省略时默认为 ``<log_path>/<experiment_name>/profiling/``。


``enabled`` 开关
------------------------------

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       enabled: false

当 ``enabled: false`` 时：

- 不会用 profiler 命令包装任何 worker。
- 不会创建输出目录。
- 其余 profiling 配置可以保留，方便后续再次开启。


输出目录
------------------------------

默认情况下，报告写入：

.. code-block:: text

   runner.logger.log_path/runner.logger.experiment_name/profiling/

例如：

.. code-block:: text

   ../results/libero_spatial_ppo_openpi/profiling/

如果希望写入固定目录，可以显式设置 ``output_dir``：

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       output_dir: /path/to/profiles/my_run


如何覆盖 worker_groups
------------------------------

在主 YAML 中覆盖 ``worker_groups``：

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       worker_groups: [ActorGroup, RolloutGroup]

如果省略 ``worker_groups`` 或设为 ``null``，则不会 profile 任何 worker。

这里有一个容易混淆的点：通道 worker 是通过 ``Channel.create(name)`` 单独启动的独立 worker group，名字通常就是 ``Env``、``Rollout``、``Actor``，独立于 ``ActorGroup`` / ``RolloutGroup`` 进程。因此只 profile ``ActorGroup`` 并不会自动覆盖 ``Actor`` 这个通道 worker；如果你想看通道本身，需要把这些名字显式加进 ``worker_groups``。

对于内置的具身 runner：

- ``ActorGroup``: actor 计算 worker
- ``RolloutGroup``: rollout 计算 worker
- ``EnvGroup``: env 计算 worker
- ``Actor``: 由 ``Channel.create("Actor")`` 创建出来的 channel worker
- ``Rollout``: 由 ``Channel.create("Rollout")`` 创建出来的 channel worker
- ``Env``: 由 ``Channel.create("Env")`` 创建出来的 channel worker


如何只 Profile 特定训练 step
------------------------------

默认情况下，profiling 会覆盖 worker 进程整个生命周期。``steps`` 可以把采样窗口收窄到指定的训练 step：

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       enabled: true
       steps: [3]            # 只 profile global step 3

多个 step：

.. code-block:: yaml

   cluster:
     profiling:
       steps: [3, 10, 50]

Hydra CLI：

.. code-block:: bash

   python ... '+cluster.profiling.steps=[3]'

当 ``steps`` 被设置时：

- 对于 ``nsight`` 后端，RLinf 会自动把 ``capture-range=cudaProfilerApi`` 和 ``capture-range-end=stop`` 注入 ``options``。
- 具身 runner 会在每个列出的 step 之前调用 ``torch.cuda.profiler.start()``，在该 step 之后调用 ``torch.cuda.profiler.stop()``。
- 最终的 trace 大小由列出的几个 step 决定，与训练总时长无关。
- ``xprofiler`` 后端会采集整个 worker 生命周期的设备活动；设置 ``steps`` 后，RLinf 只在指定的 step 标记 step 级 NVTX 区间，并仅在这些 step 中启用 worker NVTX 注解。


NVIDIA：Nsight Systems（``backend: nsight``）
---------------------------------------------

默认预设
~~~~~~~~~~~~~~~~~~

内置的 ``profile/default`` 预设如下：

.. code-block:: yaml

   backend: nsight
   enabled: true
   worker_groups: [ActorGroup, RolloutGroup, EnvGroup, Actor, Rollout, Env]
   options:
     t: cuda,cudnn,cublas,nvtx,osrt
     sample: process-tree
     cpuctxsw: process-tree
     cudabacktrace: all
     osrt-threshold: 1000
   flags: []

覆盖 ``nsys profile`` 参数
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``options`` 会被直接映射到带值的 ``nsys profile`` 参数，``flags`` 则用于输出裸 flag：

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       options:
         t: cuda,cudnn,cublas,nvtx,osrt
         sample: process-tree
         backtrace: fp
         capture-range: cudaProfilerApi
         capture-range-end: stop
       flags: [python-backtrace]

渲染规则：

- 单字符 key → ``-t cuda,...``
- 多字符 key → ``--backtrace=fp``
- ``flags`` 里的项 → ``--python-backtrace``

常用参数：

- ``t``: 需要采集的 API（``cuda``、``cudnn``、``cublas``、``nvtx``、``osrt``）
- ``sample``: CPU sampling 模式
- ``backtrace``: CPU sampling 搭配使用的回溯方式（``lbr``、``fp``、``dwarf``）
- ``cpuctxsw``: CPU 线程调度时间线
- ``cudabacktrace``: CUDA API 调用栈（会增加 overhead）
- ``capture-range`` / ``capture-range-end``: 用 NVTX 或 CUDA profiler API 控制采样窗口

Compute 路径上的 NVTX 注解
~~~~~~~~~~~~~~~~~~~~~~~~~~

RLinf 在 actor、rollout、env worker 的关键方法上使用 ``@Worker.timer("...")``。这个装饰器会记录 RLinf timer 指标，并为当前加速器打开对应的 profiling range。对 ``nsight`` 后端来说，这些 range 会在时间线和 ``nsys stats --report nvtx_sum`` 中显示为带标签的 NVTX 区间。

profiling range 只会在 profiling 窗口打开时发射。profiling 关闭时，``Worker.timer`` 仍然会记录 timing 指标，而加速器 profiling range 会退化为 no-op。

内置注解一览：

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Worker group
     - NVTX label
     - 覆盖范围
   * - Actor
     - ``actor/recv_traj``
     - 从 rollout / env 侧接收一批 trajectory
   * - Actor
     - ``actor/compute_adv``
     - Advantage / return 计算
   * - Actor
     - ``actor/run_training``
     - Policy / value 优化（forward + backward + optimizer）
   * - Actor
     - ``actor/sync_model_to_rollout``
     - 从 actor 向 rollout 广播权重
   * - Rollout
     - ``rollout/recv_obs``
     - 从 env channel 拉 observation
   * - Rollout
     - ``rollout/predict``
     - 单步 policy forward
   * - Rollout
     - ``rollout/generate``
     - 多步 generation / unroll
   * - Rollout
     - ``rollout/generate_epoch``
     - 一个完整 rollout epoch
   * - Rollout
     - ``rollout/send_actions``
     - 向 env 侧回传 action
   * - Rollout
     - ``rollout/send_traj``
     - 把完成的 trajectory 发回 actor 侧
   * - Rollout（async）
     - ``rollout/poll_weight_sync`` / ``rollout/request_weight_sync``
     - 和 actor 的异步权重同步握手
   * - Env
     - ``env/recv_actions``
     - 从 rollout 侧接收下一批 action
   * - Env
     - ``env/step`` / ``env/bootstrap_step``
     - 单步仿真器步进（以及 episode 起始的 warm-up step）
   * - Env
     - ``env/interact`` / ``env/interact_once``
     - 完整的环境交互循环（以及其中的一次子迭代）
   * - Env
     - ``env/send_obs`` / ``env/send_rollout_trajectories``
     - 向下游发送 observation / 完成的 rollout

在自定义 worker 上加注解：

.. code-block:: python

   from rlinf.scheduler.worker import Worker

   class MyWorker(Worker):
       @Worker.timer("my_worker/my_phase")
       def my_phase(self, batch):
           ...

Ad-Hoc Profiling Range
~~~~~~~~~~~~~~~~~~~~~~

在函数内部临时圈出一段区间：

.. code-block:: python

   from rlinf.scheduler.hardware import AcceleratorUtil

   class MyWorker(Worker):
       def my_phase(self, batch):
           with AcceleratorUtil.profiling_range(
               self._accelerator_type, "my_worker/inner_phase"
           ):
               run_inner_phase(batch)

上述 profiling range 辅助接口会自动分发到当前加速器后端。如果该加速器没有注册 profiling range 实现，或当前 profiling 未开启，它会退化为 no-op。


AMD：ROCm Systems Profiler（``backend: rocprof_sys``）
------------------------------------------------------

最小配置
~~~~~~~~~~~~~~~~~~

在运行配置中内联配置 ``rocprof_sys``：

.. code-block:: yaml

   backend: rocprof_sys
   enabled: true
   worker_groups: [ActorGroup, RolloutGroup, EnvGroup]
   args:
     T: hip           # 采集 HIP API 调用

RLinf 会把每个匹配 worker 的 Python 解释器包装成：

.. code-block:: text

   rocprof-sys-python [args] -- <python_interpreter>

覆盖 ``rocprof-sys-python`` 参数
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``args`` 映射到带值的 ``rocprof-sys-python`` 参数：

.. code-block:: yaml

   cluster:
     profiling:
       backend: rocprof_sys
       args:
         T: hip,hsa,rccl     # 单字符 key → -T hip,hsa,rccl
         output-format: json  # 多字符 key → --output-format=json

渲染规则：

- 单字符 key → ``-T hip,hsa,rccl``
- 多字符 key → ``--output-format=json``

注入环境变量
~~~~~~~~~~~~~~~~~~

使用 ``env`` 向被 profile 的 worker 注入额外环境变量：

.. code-block:: yaml

   cluster:
     profiling:
       backend: rocprof_sys
       env:
         ROCPROFSYS_SAMPLING_FREQ: "100"

RLinf 会自动从 ``output_dir`` 推导 ``ROCPROFSYS_OUTPUT_PATH`` 和 ``ROCPROFSYS_OUTPUT_PREFIX``；``env`` 中显式设置的值优先级更高。


昆仑芯：XProfiler（``backend: xprofiler``）
-------------------------------------------

最小配置
~~~~~~~~

启动 Ray 与训练前，确保各节点的 ``PATH`` 中均包含 ``xprofiler`` 可执行文件。在训练配置中启用 ``xprofiler``\ ：

.. code-block:: yaml

   cluster:
     profiling:
       backend: xprofiler
       enabled: true
       worker_groups: [ActorGroup]

RLinf 使用 ``xprofiler`` 启动指定的 worker，默认将各 worker 的 Trace 文件（\ ``.json``\ ）和统计报告（\ ``.csv``\ ）写入 ``output_dir``\ 。

XProfiler 在 worker 的整个生命周期内采集设备活动。\ ``steps`` 仅控制 NVTX 标记的范围，默认标记所有训练步，可以按需设置待排查的 step。例如，设置 ``steps: [3]`` 时，仅标记第 4 个训练步及其内部操作。

配置采集参数
~~~~~~~~~~~~

``xprofiler`` 专属字段如下：

.. list-table::
   :header-rows: 1
   :widths: 18 24 58

   * - 配置项
     - RLinf 默认行为
     - 说明
   * - ``options``
     - ``xpu: all``\ 、\ ``r: 500``
     - 设置需要指定参数值的命令行选项。

       可选参数：

       - ``xpu`` 指定采集设备，支持单卡（\ ``"0"``\ ）、多卡（\ ``"0,1"``\ ）或当前 worker 可见的全部设备（\ ``all``\ ）。
       - ``r`` 设置 Trace 时间分辨率（ns）。
       - ``b`` 设置 Trace 缓冲区大小（MB）。
       - ``cpu-sampling-interval`` 设置 CPU 采样间隔（ns）。
       - ``e`` 和 ``report-csv-file`` 分别指定 Trace 文件和 CSV 统计报告的输出路径，默认由 RLinf 在 ``output_dir`` 下自动生成。

       在 ``options`` 中将 ``report``\ 、\ ``xputx`` 或 ``cpu`` 设为 ``false``\ ，可关闭对应的默认开关，例如 ``cpu: false``\ 。
   * - ``flags``
     - 启用 ``report``\ 、\ ``xputx`` 和 ``cpu``
     - 设置无需指定参数值的命令行开关，不能与 ``options`` 中的参数重名。

       默认开关：

       - ``report`` 启用性能统计并导出 CSV 报告。
       - ``xputx`` 采集 XPUTX 事件，用于记录 NVTX 标记。
       - ``cpu`` 启用 CPU 监控。

       可选开关：

       - ``s`` 追踪 kernel 在 SSE 上的执行过程。
       - ``A`` 采集 CPU 侧的 XRE API 调用。
       - ``gzip`` 压缩输出文件。
   * - ``socket_dir``
     - ``/tmp``
     - 指定各 worker 临时通信子目录的父目录。RLinf 会为每个 worker 创建 ``xp.XXXXXX`` 子目录，最终路径 ``<socket_dir>/xp.XXXXXX/xprofiler.sock`` 须短于 108 字节（即 ``socket_dir`` 不超过 82 字节）。
   * - ``library_path``
     - ``null``
     - 指定 NVTX 兼容库 ``libxpuToolsExt.so`` 的绝对路径。
   * - ``env``
     - ``null``
     - 为目标 worker 设置额外的环境变量，例如 ``LD_LIBRARY_PATH``\ 。不要依赖 ``env`` 来定位 ``xprofiler``\ ：Ray 启动时，各节点的 ``PATH`` 中就必须已包含 ``xprofiler``\ 。

RLinf 会自动管理 ``--socket-path`` 和内部 socket 环境变量。配置 socket 目录用 ``socket_dir``\ ，配置 NVTX 兼容库用 ``library_path``\ ，不要手动覆盖这些受管设置。

自定义采集参数示例：

.. code-block:: yaml

   cluster:
     profiling:
       backend: xprofiler
       enabled: true
       worker_groups: [ActorGroup]
       options:
         xpu: "0"
         b: 512
         cpu: false
       flags: [s]

注意事项
~~~~~~~~

避免对共用同一张 XPU 的多个 worker 同时开启 XProfiler。

- 多个 worker 组共用 XPU 时，每次只在 ``worker_groups`` 中指定一个组。

  .. code-block:: yaml

     cluster:
       num_nodes: 1
       component_placement:
         actor,env,rollout: "0-1"
       profiling:
         backend: xprofiler
         enabled: true
         worker_groups: [ActorGroup]

- 各 worker 组使用独立的 XPU 时，可以同时采集多个组。

  .. code-block:: yaml

     cluster:
       num_nodes: 1
       component_placement:
         actor: "0-1"
         rollout: "2-3"
         env: "4-5"
       profiling:
         backend: xprofiler
         enabled: true
         worker_groups: [ActorGroup, RolloutGroup, EnvGroup]


PyTorch Profiler
------------------------------

RLinf 的进程内 profiler 支持 CPU、CUDA 与昇腾 NPU。它适配 CPU/CUDA 的 ``torch.profiler`` 与 NPU 的 ``torch_npu.profiler``，各组件共用一套配置、调度与输出约定。

覆盖范围：

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - 组件
     - 配置
     - 后端与模式
   * - Megatron actor/critic
     - ``actor.megatron`` 或 ``critic.megatron`` 下的 ``use_profiler`` 与 ``profiler``
     - CUDA，schedule 模式。昇腾上 NPU 后端已接线，但 Megatron 栈尚未移植，目前只支持 CUDA。
   * - FSDP supermimic
     - ``actor.use_profiler`` + ``actor.profiler``
     - CUDA 与 NPU，schedule 模式。
   * - FSDP 具身 actor
     - ``actor.use_profiler`` + ``actor.profiler``
     - CUDA 与 NPU，step-window 模式。每次训练更新记录一个窗口。
   * - HF rollout
     - ``rollout.use_profiler`` + ``rollout.profiler``
     - CUDA 与 NPU，step-window 模式。
   * - SGLang/vLLM rollout
     - —
     - 不支持；这两个引擎在独立进程中运行 profiler。

``profiler`` 字段：

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - 字段
     - 默认值
     - 说明
   * - ``output_dir``
     - 必填或自动推导
     - trace 输出目录。Megatron 与 FSDP supermimic 需要显式设置；省略时，FSDP 具身 actor 与 HF rollout 分别使用 ``<log_path>/<experiment_name>/profiling/actor`` 与 ``.../rollout``。
   * - ``activities``
     - ``["cpu", "cuda"]``
     - 采集的活动：``"cpu"``、``"cuda"`` 或 ``"npu"``。NPU 后端会把 ``"cuda"`` 映射为 NPU 并警告一次；torch 后端遇到 ``"npu"`` 会在启动时报错。
   * - ``device``
     - ``"auto"``
     - 后端：``"auto"``、``"cuda"``、``"npu"`` 或 ``"cpu"``。``auto`` 按 worker 的加速器类型选择：NPU worker 用 NPU，其他加速器 worker 用 CUDA，否则用 CPU。
   * - ``steps``
     - ``null``
     - 要记录的 step。``null`` 选择 schedule 模式；非空的非负整数列表选择 step-window 模式。
   * - ``max_calls``
     - ``null``
     - step-window 模式下最多记录的窗口数。rollout 每个训练 step 记录一个窗口，可用它限制总窗口数。
   * - ``profiler_level``
     - ``"Level1"``
     - ``torch_npu`` 的 ``ProfilerLevel`` 成员名（仅 NPU）。
   * - ``aic_metrics``
     - ``"PipeUtilization"``
     - ``torch_npu`` 的 ``AiCMetrics`` 成员名（仅 NPU）。
   * - ``record_shapes``
     - ``false``
     - 记录算子的输入形状。
   * - ``profile_memory``
     - ``true``
     - 记录显存分配。
   * - ``with_stack``
     - ``false``
     - 记录每个算子的 Python 调用栈。
   * - ``with_flops``
     - ``true``
     - 估算 FLOPs。``torch_npu`` 版本不支持该参数时会丢弃并警告一次。
   * - ``with_modules``
     - ``false``
     - 将算子关联到 ``nn.Module`` 层级。
   * - ``export_tensorboard``
     - ``true``
     - 输出 TensorBoard 格式的 trace（schedule 模式）。
   * - ``export_chrome_trace``
     - ``true``
     - 输出 Chrome trace JSON 文件（schedule 模式）。
   * - ``chrome_filename_prefix``
     - ``"chrome_trace"``
     - Chrome trace 文件名前缀。
   * - ``schedule_warmup``
     - ``1``
     - 每个周期的 warmup 步数（schedule 模式）。
   * - ``schedule_active``
     - ``3``
     - 每个周期记录的步数（schedule 模式）。
   * - ``schedule_repeat``
     - ``2``
     - 周期数（schedule 模式）。

未知字段以及非法的 ``steps``、``max_calls`` 会在构造时报错。

两种模式
~~~~~~~~~~~~~~~~~~

**Schedule 模式：** ``steps`` 为 null 时，profiler 按 ``schedule_warmup``、``schedule_active``、``schedule_repeat`` 循环预热与记录，等待长度由 micro-batch 数推导。Megatron 与 FSDP supermimic 走这条路径。

输出写入 ``<output_dir>/tensorboard/fwd`` 与 ``.../fwd_bwd``；选择 Chrome 导出而非 TensorBoard 时写入 ``<output_dir>/fwd`` 与 ``.../fwd_bwd``。

**Step-window 模式：** ``steps`` 非空时，worker 在选中的训练更新（FSDP 具身 actor）或 rollout step（HF rollout）外记录一个窗口。每个窗口写入 ``<output_dir>/rank<rank>/step<step>``，多个 step 不会互相覆盖。异步或解耦运行时，rollout 的 ``steps`` 指 worker 当前服务的权重版本，和 runner 的 global step 在两次权重同步之间可能不一致。

昇腾 NPU 输出
~~~~~~~~~~~~~~~~~~

昇腾上 NPU trace 由 ``torch_npu`` 自行写出；用 MindStudio Insight 或 TensorBoard 打开 step 目录下的 ``trace_view.json``。``torch_npu`` 不接受的字符（例如时间戳目录中的 ``:``）会替换为下划线。异步 profiling 窗口应保持短小，长跑时避免 ``with_stack: true``。

预设与启用
~~~~~~~~~~~~~~~~~~

预设文件 ``examples/embodiment/config/profile/profiler.yaml`` 给出面向 NPU 的公共字段默认值。在 ``defaults`` 中加入：

.. code-block:: yaml

   defaults:
     - profile/profiler@actor.profiler
     - profile/profiler@rollout.profiler

在 ``defaults`` 中加入预设后，在主 YAML 中打开开关并列出要记录的 step：

.. code-block:: yaml

   actor:
     use_profiler: true
     profiler:
       steps: [1]
   rollout:
     use_profiler: true
     profiler:
       steps: [1]
       max_calls: 1

完成预设配置后，也可以通过 Hydra CLI 开启：

.. code-block:: bash

   rlinf train libero_goal_grpo_openvlaoft \
       +actor.use_profiler=true actor.profiler.steps=[3,10] \
       +rollout.use_profiler=true rollout.profiler.steps=[3,10]

预设使用 ``activities: ["cpu", "npu"]``。在 CUDA 上改为 ``activities: ["cpu", "cuda"]``；请求当前后端不支持的活动会在启动期报错。profiling 会带来额外开销，生成的 trace 也很大，只记录少数 step。


推荐使用方式
------------------------------

NVIDIA 第一轮定位：

- 先用 ``profile/default@cluster.profiling``。
- 保持 ``enabled: true``，用默认 preset 同时采集 CUDA timeline 和 CPU runtime。
- 在确认目标 worker 已经发出 NVTX range 之前，不要急着加 ``capture-range: nvtx``。
- 对长时间训练任务，使用 ``steps: [3]`` 限制 trace 大小。

AMD 第一轮定位：

- 内联配置 ``rocprof_sys``：

  .. code-block:: yaml

     cluster:
       profiling:
         backend: rocprof_sys
         enabled: true
         worker_groups: [ActorGroup, RolloutGroup, EnvGroup]
         args:
           T: hip

- 确认 ``rocprof-sys-python`` 已经在每个 worker 环境的 ``PATH`` 中。
- 运行结束后检查 ``output_dir`` 下的 ``.json`` 或二进制 trace 文件。

昆仑芯第一轮定位：

- 内联配置 ``xprofiler``：

  .. code-block:: yaml

     cluster:
       profiling:
         backend: xprofiler
         enabled: true
         worker_groups: [ActorGroup]
         steps: [3]

- 启动 Ray 前，确认各节点的 ``PATH`` 中均已包含 ``xprofiler``\ 。通过 ``steps`` 参数设置需要排查的 step。
- 运行结束后，查看 ``output_dir`` 下各 worker 的 ``.json`` 和 ``.csv`` 文件。

昇腾第一轮定位：

- 在 ``defaults`` 中加入两个 profiler 预设，把 ``steps`` 设为要观察的 step，并打开 ``actor.use_profiler`` 与 ``rollout.use_profiler``。
- 需要同时看设备负载时，开启 ``cluster.hardware_stats``。


Tracing
------------------------------

与 GPU Profiling 聚焦单个进程不同，Tracing 给出全局视角：它记录 RLinf 自身计时区间在 runner 和所有 Ray worker（环境、Rollout、Actor 等）上的执行时间线，并导出为 Chrome Trace 格式做交互式可视化。开销极低，是查看各阶段如何重叠、关键路径在哪的最快方式。

工作原理
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 启用追踪后，cluster 会在启动时把 **tracer**\ （位于节点 rank 0 的单个 Ray actor）与其他调度器管理进程一并启动。
2. 每个 worker 和 driver 都按统一方式自主获取其代理——没有进程级客户端、缓冲区或后台线程。
3. 所有计时区间——runner 计时区间（如 ``step``、``generate_rollouts``）与 worker 的 ``Worker.timer`` 区间（如训练、交互与推理步骤）——都会发出追踪事件，直接发送给 tracer，由其追加写入 JSONL 追踪文件。

如何启用追踪
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

由于 tracer 是一个 cluster manager，其配置位于 ``cluster.tracer``，无需单独启动服务器进程：

.. code-block:: yaml

   cluster:
     tracer:
       enable: true
       output_file: null    # 默认为 <log_path>/<experiment_name>/trace/trace_events.jsonl

也可以直接通过 Hydra CLI 开启：

.. code-block:: bash

    python3 examples/embodiment/train_embodied_agent.py \
        --config-name libero_spatial_ppo_openpi_pi05 \
        +cluster.tracer.enable=true

若未设置 ``output_file``，追踪事件会写入节点 rank 0 上的 ``runner.logger.log_path/runner.logger.experiment_name/trace/trace_events.jsonl``。

如何添加自定义 Span
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

计时区间会被自动追踪。在 worker 中，``@Worker.timer(...)`` 和 ``with self.worker_timer(...)`` 默认会发出追踪事件；传入 ``trace=False`` 可以让某个 timer 不参与追踪。若只需要追踪而不需要计时，``Tracer`` 提供起止标记、span 上下文管理器与函数装饰器（如下例所示）：

.. code-block:: python

   from rlinf.scheduler import Tracer

   with Tracer.trace_span("data_preprocess", cat="actor"):
       preprocess()

追踪关闭时，所有追踪 API 都是 no-op，因此这些调用可以安全地留在不开启追踪的代码路径中。

追踪可视化
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在运行完成或执行期间，你可以对追踪数据进行可视化：

1. 找到输出的 JSONL 文件（例如 ``trace_events.jsonl``）。
2. 使用 ``jq`` 将 JSON Lines 格式转换为单一 JSON 数组（Perfetto 需要该格式）：

   .. code-block:: bash

       jq -s . trace_events.jsonl > trace_events.json

3. 打开基于 Chrome 的浏览器并导航至 `Perfetto UI <https://ui.perfetto.dev/>`_ 或 ``chrome://tracing``。
4. 点击 **Open trace file** 并选择你转换后的 ``trace_events.json`` 文件。

你将看到一个交互式甘特图，展示执行层次、Actor 等待时间和系统瓶颈，每个进程按其 worker 名（如 ``ActorGroup:0``）或 ``driver`` 标注。


硬件指标统计
------------------------------

``cluster.hardware_stats`` 在每个计算 worker 的后台线程中采样设备，并按日志步把窗口聚合值（均值、最大值、最小值）上报到 ``hw/`` 指标命名空间。用于确认 actor、rollout、critic 等 worker 是否让计算卡保持忙碌。采样默认关闭，在后台线程中运行。各指标的含义见 :doc:`../reference/metrics`。

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - 字段
     - 默认值
     - 说明
   * - ``enable``
     - ``false``
     - 总开关。只有设为 ``true`` 才开始采样。
   * - ``interval``
     - ``1.0``
     - 每个 worker 的采样间隔（秒）。小于 ``0.05`` 会被提升到 ``0.05``。
   * - ``worker_groups``
     - ``"all"``
     - 要采样的 worker 标签：``"all"``、单个标签或列表。可用标签为 ``actor``、``rollout``、``env``、``reward``、``critic``、``actor_inference``、``critic_inference``，匹配不区分大小写。

具身任务采样 ``actor``、``rollout``、``env``、``reward``、``critic`` 组。

SFT 任务采样 ``actor`` 组。

推理与 Agent 任务还会暴露 ``actor_inference`` 与 ``critic_inference``。

共置运行时，推理别名复用 ``actor`` 与 ``critic`` 组。共享组只采集一次，同一窗口会发布到每个被选中的标签下，因此只选别名也会在该别名下记录指标；同时选中两个标签时同一窗口会发布两次。推理组独立部署时，别名是独立的组，可以直接选择。

最小配置：

.. code-block:: yaml

   cluster:
     hardware_stats:
       enable: true

也可以用 Hydra CLI 开启：

.. code-block:: bash

   rlinf train libero_spatial_ppo_openpi \
       +cluster.hardware_stats.enable=true

只采样 actor 与 critic 组，并提高采样频率：

.. code-block:: yaml

   cluster:
     hardware_stats:
       enable: true
       interval: 0.5
       worker_groups: [actor, critic]

昇腾 NPU 的利用率读取
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

利用率通过 DCMI 读取（``$ASCEND_HOME_PATH/driver`` 或 ``/usr/local/Ascend/driver`` 下的 ``libdcmi.so``）；库缺失或调用出错时回退到 ``npu-smi`` 命令行。两者都不可用时（例如容器未挂载驱动），利用率会被省略，只上报显存指标。探针失败不会抛出异常。

显存占用率经 ``torch_platform`` 读取。只有利用率依赖厂商探针，因此非昇腾运行（或没有 DCMI、``npu-smi`` 的昇腾运行）仍会上报 ``hw/<label>/mem/*``。

昇腾上采样器还会上报卡级绝对 HBM 占用与容量（``hbm_used_gib``、``hbm_total_gib``）；``mem/*`` 照常上报，但省略 allocator 级的 ``mem_allocated_gib`` 与 ``mem_reserved_gib``。

指标查看位置
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

控制台表格与 ``metrics.log`` 会在每个日志步把 ``hw/`` 指标打印在 ``Hardware`` 分类下。

TensorBoard 默认写入 ``<log_path>/tensorboard/``。开启 ``runner.per_worker_log: true`` 后，全局日志写入 ``tensorboard/all/``，各 rank 日志写入 ``<log_path>/worker_logs/<worker_group_name>/rank_<i>/tensorboard/``。WandB 与 SwanLab 同样上报 ``hw/`` 指标。

.. warning::

   昇腾上如果 ``hw/`` 中有显存指标但没有 ``util``，说明 DCMI 与 ``npu-smi`` 都不可用，请检查容器是否挂载昇腾驱动，或在宿主机上运行。CUDA 等没有厂商探针的后端只上报显存指标，缺少 ``util`` 属正常现象。缺少 ``samples`` 键表示该窗口没有采到样本，通常发生在采样线程未启动或所有采样都失败时。

进程指标
-------------------------------

设置 ``runner.perf_monitor: true`` 后，每个训练步都会记录 CPU 时间、平均 CPU 核数、进程 RSS 与 torch allocator 内存。上报这些指标的有 FSDP 具身 actor、SFT actor、Reasoning actor、PPO critic、HF rollout 与 env worker。共置的 Reasoning 运行还会把共享 actor 与 critic 组的数值以推理别名发布。env worker 的 CPU 时间包含仿真器与渲染子进程，actor 与 rollout 只统计自身进程；所有上报 worker 的 RSS 都按进程树统计。指标名与聚合规则见 :doc:`../reference/metrics`。

.. code-block:: yaml

   runner:
     perf_monitor: true

完整性能观测配置
------------------------------------

同时开启进程指标、各 rank 日志、硬件采样与 tracing，可在一次运行中采集完整的性能数据：

.. code-block:: yaml

   runner:
     perf_monitor: true
     per_worker_log: true
   cluster:
     hardware_stats:
       enable: true
       interval: 0.5
       worker_groups: [actor, rollout]
     tracer:
       enable: true

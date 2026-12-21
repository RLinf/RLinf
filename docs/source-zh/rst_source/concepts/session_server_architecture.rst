Session Server 架构
===================

在 RLinf 中，session server 是多轮 Agent 与具身 SGLang 工作流统一的 rollout 数据面。在多轮 Agent 训练中，它通过 HTTP（``/generate`` 与 OpenAI 兼容的 ``/v1/chat/completions``）代理 SGLang server，将同组轨迹固定路由到同一个服务实例以复用前缀 KV Cache，并把大体积轨迹数据保存在 rollout 节点本地，不经主节点中转。

session server 数据面与调度方式、placement 相互独立，同步或共置（collocated）Runner 同样可以复用这套服务组与本地 Payload Channel。多轮 Agent 训练在分离式异步 Runner（``runner.async_mode: true``）与 Megatron 或 FSDP Actor 上使用 HTTP 传输（``session_server.transport: http``），下文即按这一端到端流程展开；具身 SGLang 评测与 RL 训练复用同一套 worker 组并走 RLinf channel 传输（``session_server.transport: channel``，见 :doc:`具身 Rollout 模型（SGLang） <../extending/sglang_embodied_model>`）。如需接入其他自定义 Runner，见 :ref:`在其他 Runner 中复用数据面 <session-server-custom-runner>`。

端到端架构
----------

在 RLinf 内置的异步配置下，Actor 与 Rollout 放置在互不重叠的 GPU 上，Actor 更新权重期间采样持续运行。主节点负责任务调度与过滤（**控制面**），rollout 节点负责推理生成、多轮或具身交互与轨迹本地暂存（**统一数据面**），Actor 节点负责拉取轨迹并更新权重（**训练面**）。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/session_server_architecture_v2_zh.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: RLinf 统一 session server 三平面架构：控制面 Rollout Buffer、统一数据面（Agent Loop 与具身环境调用方、含传输代理与可插拔入口及异步写入器与本地 Payload Channel 的 session server、SGLang Router 与推理服务），以及训练面 Actor 阶段与权重同步

   多轮 Agent 与具身 SGLang 工作流统一的控制面、统一数据面与训练面架构。

一次完整的异步训练循环按七个环节运转：

1. **任务投放与准入控制。** Rollout Buffer 从数据集读取 prompt 或初始状态，只要在途组数和缓冲组数都未达上限，就持续向 Agent Loop 投放任务组。
2. **多轮 Agent 交互。** 每个任务组在 rollout 节点上并发执行多条轨迹。每轮由 Agent Loop 通过 session server 发送生成请求，再调用 Tool / Env Worker 执行工具或推进环境，全过程与 Actor 训练重叠。
3. **缓存感知路由与本地持久化。** session server 通过共享的 SGLang Router 将同组请求转发到固定的 SGLang Server 实例以复用前缀 KV Cache；拿到生成结果后先回复 Agent Loop，再在后台把该轮 token、logprob 与权重版本写入本节点的 Payload Channel。
4. **元数据上报与组过滤。** 整组轨迹结束后，session server 只向 Rollout Buffer 上报轻量元数据（奖励、token 数、权重版本与 payload 引用）。Rollout Buffer 丢弃奖励完全相同的组或过期组，并直接在 rollout 侧的 Payload Channel 上删除对应 key，无效数据不会传往主节点。
5. **有效批次交付。** Rollout Buffer 攒够一个训练批次后，把有效组的元数据交给 Actor。
6. **按需拉取与参数更新。** Actor 按引用直接从 rollout 侧的 Payload Channel 拉取有效轨迹，完成 DP 负载均衡、序列装配与参数更新。
7. **权重同步。** 每次优化器更新后，异步 Runner 暂停 SGLang Server 生成，把新权重从 Actor 同步到各推理服务、恢复生成，再刷新 Rollout Buffer 与各 session server 的权重版本号。

单组多轮生命周期
----------------

单个任务组从打开会话到 Actor 拉取或原地释放分为四个阶段：

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/session_server_lifecycle_zh.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: 单个多轮任务组从打开会话、多轮交互与异步写入、关闭上报到控制面过滤分流与按需拉取的生命周期

   单个多轮任务组从打开会话到按引用拉取训练或原地释放缓存的完整生命周期。

同一组的所有轨迹固定路由到同一个 session server 和同一个 SGLang Server 实例，让同组样本与多轮交互共享前缀 KV Cache。每轮先返回结果再后台写入，可以把序列化开销隐藏在工具调用或环境步进期间；未通过过滤的组直接按 key 在 rollout 节点原地释放，不占用训练节点带宽。

接入新训练任务
--------------

Runner、Rollout Buffer、session server、Payload Channel、SGLang Server 与 Actor 都是跨任务复用的公共底座。新增多轮训练任务时，无需修改分布式运行时，只需提供任务专属的交互层与配置：

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - 模块
     - 归属
     - 职责
   * - **Agent Loop**
     - 必选
     - 负责 prompt 组织、单条轨迹的多轮交互（token-ID 或 OpenAI chat 接口）、工具或环境调用与最终打分。
   * - **Tool / Env Worker**
     - 可选
     - 在独立进程中封装外部检索或有状态代码沙箱与环境，避免 I/O 阻塞推理。
   * - **数据集与配置**
     - 必选
     - 提供任务 prompt 或初始状态数据集，在 YAML 中开启 ``runner.async_mode: true`` 与 ``session_server.enable: true``，设置 ``agentloop.task_name``，并为 Actor 与 Rollout 分配独立 GPU。

内置配置支持使用 Megatron 或 FSDP Actor 运行多轮文本与工具调用 Agent。多模态 Agent 训练支持 FSDP 与 Megatron-Bridge Qwen3-VL / Qwen3.5-VL Actor，通过共享 SGLang Router 转发多模态 TITO ``input_ids + image_data`` 并以内容寻址 ``/media/<sha256>`` URL 缓存历史图像；其他 Megatron 模型在收到多模态 payload 时会直接报错退出。白盒与黑盒的代码接入边界见 :doc:`新增 Agent <../extending/agents/index>`。如果工作流需要不同的执行调度循环，可按下一节方式在自定义 Runner 中复用同一套数据面。

.. _session-server-custom-runner:

在其他 Runner 中复用数据面
--------------------------

如需采用其他执行循环（如同步或共置 Runner、自定义多阶段调度，或拥有独立 Runner 的有状态环境工作流），可以将支持 HTTP 或 RLinf channel 的 session server 代理与本地 Payload Channel 直接接入目标 Runner。

接入 session server 的自定义 Runner 需满足两项契约：

1. **组标识全局唯一。** 每个采样请求都要携带唯一的组 ID 与任务名，供 session server 按组索引会话与本地 payload。
2. **完整批次与原地清理。** 某个组中止或被过滤（如奖励完全相同）时，删除其本地 payload key 并补发新任务，确保 Actor 每步仍收到完整训练批次。

Runner 按四个阶段编排 session server 的生命周期：

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 阶段
     - 编排职责
   * - **1. 启动进程**
     - 按轮询方式分布到各 rollout 节点启动单个多 rank 的 session server Worker 组；开启路由时，在首个 rollout 节点启动共享 SGLang Router。
   * - **2. 初始化服务**
     - SGLang server 就绪后，初始化 session server 组、按 rank 创建本地 Payload Channel、向 Router 注册推理服务地址并以非阻塞方式启动服务。随后将 session 代理句柄（HTTP 或 RLinf channel）传给调用方（Agent Loop 或 Env Worker），首次权重同步后下发初始权重版本号并启动采样。
   * - **3. 每步循环**
     - 将 Payload Channel 传入 Actor 训练，同时按 rank 监控各服务停止句柄，任一 rank 异常退出时立即终止训练；每次权重同步后刷新权重版本号，每步汇总指标。
   * - **4. 清理退出**
     - 先停止 session server 组并等待在途请求结束，再停止共享 Router。

可参考 Search-R1（``examples/agent/searchr1/train.py``）与具身训练入口脚本（``examples/embodiment/train_embodied_agent.py``）了解统一 session server 组与可选 Router 的启动接线。在 Agentic token-ID 路径上，进入正式训练前可先开启 ``session_server.verify_assembly: true`` 运行数步，确认轨迹逐字段装配与直连路径一致且本地 payload 正常清空、无泄漏。

更新同卡部署的 vLLM 服务
--------------------------

``tests/e2e_tests/reasoning/wte`` 中的单卡示例使用同步 Runner。会话服务把补全请求转发给 RLinf 管理的 vLLM 进程。两次请求之间，Runner 暂停推理并清空前缀缓存。FSDP Actor 逐桶聚合权重，通过权重传输引擎（WTE）用 CUDA IPC 直接发送给 vLLM。Rollout Worker 管理服务进程并核对已加载的版本。核对通过后，Runner 才向会话服务发布版本并恢复推理。

示例对一个小型 Llama 模型做两次更新，每次都检查服务端参数和生成的 token。请在可信的隔离主机上运行。接收端用独立的 Python 环境运行 vLLM 0.34.0，在回环地址上启用开发接口和 pickle 反序列化。将 ``WTE_SERVER_BIN`` 设为该环境中 ``vllm`` 可执行文件的绝对路径，然后在 RLinf 的 Agentic 环境中，从仓库根目录运行测试。

.. code-block:: bash

   PYTHONPATH="$PWD:$PWD/tests/e2e_tests/reasoning/wte" python -m pytest -s tests/e2e_tests/reasoning/wte/test_rollout.py

传输中断时，接收端可能已经写入了部分参数。此时应保持暂停，从已知的检查点重启服务，确认权重一致后再恢复推理。

下一步
------

- **开启与调优训练：** 查阅 :doc:`Agentic 工作流 <../guides/agent-workflows/index>` 中的 :doc:`异步 Agent RL <../guides/async_agentic>` 与 :doc:`Session Server <../guides/session_server>`。
- **编写新任务代码：** 参考 :doc:`新增 Agent <../extending/agents/index>`，实现白盒 Agent Loop 或接入 OpenAI API 黑盒 Agent。
- **接入具身 SGLang 模型：** 参考 :doc:`具身 Rollout 模型（SGLang） <../extending/sglang_embodied_model>`，在统一 session server 数据面上挂载自定义具身模型适配器。
- **查看可运行配方：** 前往 :doc:`Agent 训练 <../examples/agentic/agents/index>` 浏览完整多轮 Agent 配置。

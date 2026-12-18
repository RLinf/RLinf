Session Server
==============

Session Server 在 rollout 节点保存多轮 Agent 轨迹。节点 0 上的 Buffer Worker 只接收组元数据，Actor 取回各轮输入、回复和 logprob 后组装训练序列。Session Server 通过 SGLang Router 转发生成请求，也提供兼容 OpenAI 的 ``/v1/chat/completions`` 接口。

多轮图文任务可直接查看 :ref:`在自定义 Agent 中逐轮传图 <session-server-images>`。了解数据流和训练流程，参见 :doc:`Session Server 架构 <../concepts/session_server_architecture>` 与 :doc:`异步 Agent RL <async_agentic>`。具身 SGLang 评测与 RL 训练（使用 ``session_server.transport: channel``）见 :doc:`具身 Rollout 模型（SGLang） <../extending/sglang_embodied_model>`。

何时启用
--------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 维度
     - 说明
   * - **适用场景**
     - 同组轨迹共享长前缀、每组数据量大（如长上下文或大组规模）、node 0 内存紧张，或 Agent 直接调用 OpenAI chat completions 接口。
   * - **保持默认**
     - Agentic 任务使用同步或评测 Runner、需要 ``pause_mode: drain``，或小规模训练不希望额外部署服务进程时保持关闭；具身 SGLang 训练与评测默认通过 ``transport: channel`` 自动启用。
   * - **启动组件**
     - Agentic 任务在 rollout 节点上启动 HTTP session server、每个服务对应的 payload channel 以及 1 个共享 SGLang Router；具身 SGLang 任务通过 RLinf channel（``transport: channel``，不启动 HTTP 服务）运行 session server，Router 按需启用。

开启与启动
----------

以下配置说明面向 **Agentic** 任务（具身 SGLang 训练与评测默认自动通过 ``transport: channel`` 启用 session server）。在异步 Agentic 配置中添加：

.. code-block:: yaml

   session_server:
     enable: true

Agentic 任务启动校验要求满足以下条件：

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 配置项 / 依赖
     - 要求
   * - ``runner.async_mode`` 与 Actor
     - ``True``，且 Actor 使用 Megatron 或 FSDP
   * - ``session_server.transport``
     - ``http``\ （Agentic 任务须为 ``http``；具身任务须为 ``channel``）
   * - ``rollout.router.enable``
     - ``True``\ （Agentic 任务默认开启）
   * - ``rollout.sglang.backend_type``
     - ``server``
   * - ``rollout.pause_mode``
     - ``retract`` 或 ``in_place``\ （不支持 ``drain``）
   * - ``cluster.auto_scheduler``
     - ``False``
   * - Python 包
     - 已安装 ``sglang_router``

示例：Search-R1
~~~~~~~~~~~~~~~

``examples/agent/searchr1/config/train_qwen2.5_async_session_server.yaml`` 继承 ``train_qwen2.5_async.yaml``\ （node 0 运行 Megatron Actor，node 1 运行 8 个 TP1 SGLang Rollout 实例），并开启 Session Server 与 ``rollout.router.policy: manual``。

按 :doc:`多节点部署 <multi_node>` 启动双机 Ray 集群并按 :doc:`Search-R1 </rst_source/examples/agentic/searchr1/index>` 启动检索服务后，在 head 节点传入本地路径直接启动：

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_async_session_server \
     'data.train_data_paths=["./Search-R1-Data/train.jsonl"]' \
     rollout.model.model_path=./Qwen2.5-3B-Instruct \
     tools.search.server_addr=0.0.0.0:8000

单机 8 卡运行（无需多节点 Ray 集群）可直接用 ``examples/agent/searchr1/config/train_qwen2.5_fsdp_async_session_server.yaml``\ （GPU 0–3 运行 FSDP2 Actor，GPU 4–7 运行 4 个 TP1 SGLang Rollout 实例）：

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_fsdp_async_session_server \
     'data.train_data_paths=["./Search-R1-Data/train.jsonl"]' \
     rollout.model.model_path=./Qwen2.5-3B-Instruct \
     tools.search.server_addr=localhost:8000

工作原理
--------

session server 将调度（**控制面**）与轨迹存储（**数据面**）分离，完整架构与生命周期图见 :doc:`Session Server 架构 <../concepts/session_server_architecture>`：

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - 平面
     - 传递内容
     - 负责组件
   * - **控制面**
     - 组元数据（reward、权重版本、token 数、payload 引用）
     - Buffer Worker（准入、丢弃、交付）与 Runner（训练、权重同步）
   * - **数据面**
     - Generate 请求与记录的多轮轨迹 payload
     - session server、SGLang Router、推理引擎与 payload channel（直到 Actor 拉取）

每个组依次经过四个步骤：

1. **建立会话：** Agent Loop 为每条轨迹打开一个 session，同组全部 session 固定路由到同一个 session server。

2. **生成记录：** session server 经 Router 转发每轮请求，记录 token、logprob 与权重版本，先回复 Agent，再在后台写入 payload channel。

3. **结束会话：** Agent Loop 关闭轨迹、上报 reward，并记录每轮保留的 token 长度（例如 Search-R1 在 ``</search>`` 处截断）。

4. **组装训练样本：** 整组完成后元数据发往 Buffer Worker；交付时 Actor 按引用拉取 payload 并组装训练序列。

权重同步等控制调用仍由各 Rollout Worker 直接发给对应引擎，不经过 Router。

.. note::

   **故障语义：** 仅连不上 Router 时才会重试（请求尚未到达引擎）。单次 payload 写入失败或超时只会作废并丢弃当前组；generate 超时、引擎中止或 payload channel 崩溃会直接终止训练。

.. _session-server-images:

在自定义 Agent 中逐轮传图
-------------------------

使用 FSDP 或 Megatron-Bridge Qwen3-VL / Qwen3.5-VL Actor 与 HTTP Session Server 时，从首轮起调用 ``generate_multimodal``，即使首轮只有文字。每轮只发送新增的 ``text`` 和新图 ``image_data``。Session Server 会保留历史图片和回复。保持 ``session_server.verify_assembly=false``。

多轮训练建议使用 SGLang 0.5.22，每轮同时传入新增文本的 ``input_ids``。这样 Session Server 可以直接复用模型生成的 token ID。每张图只放一个图片占位符，无需自行展开。

如果 Agent 没有分词器，可设置 ``rollout.detokenize=true``，每轮都省略 ``input_ids``。此时推理端会对历史文本重新分词，得到的 token ID 可能与模型生成时不同。同一会话中不能切换这两种方式。

下例在 ``run_session_trajectory`` 中发送一张 Base64 编码的图片 ``image_b64``，再追问图片中物体的颜色。首轮文本 ``first_text`` 已套用对话模板，包含问题和图片标记 ``<|vision_start|><|image_pad|><|vision_end|>``。追问时根据首轮回复是否已有结束符选择分隔方式，避免重复添加结束符。

.. code-block:: python

   from rlinf.data.multimodal_episode import render_incremental_user_delta

   async def ask(text, images=None):
       return await self.session_proxy.generate_multimodal(
           binding.group_id,
           binding.session_id,
           text=text,
           input_ids=self.tokenizer.encode(text, add_special_tokens=False),
           image_data=images,
       )

   first = await ask(first_text, [image_b64])
   followup, after_eos = render_incremental_user_delta(
       self.tokenizer, {"role": "user", "content": "What color is it?"}, {}
   )
   ended = first["output_ids"][-1:] == [self.tokenizer.eos_token_id]
   reply = await ask(after_eos if ended else followup)
   text = self.tokenizer.decode(reply["output_ids"], skip_special_tokens=True)
   reward = float(text.strip() == answer.strip())
   return None, {}, reward

Runner 会关闭会话并上报奖励。多轮图文对话会合成一条训练样本。若需返回 ``extra_fields_train``，用 ``{"extra_fields_train": {"idx_to_sub_traj": [0]}}`` 替换上例的空字典，每个字段只填一个值。

.. dropdown:: 排查图片或 token ID 不一致

   - 每张新图在 ``text`` 中对应一个完整标记。按标记出现的顺序传图。即使总长度相同，两张图各自占用的 token 数也可能对调。
   - 确认推理端和训练端使用相同的图片缩放与归一化参数。
   - 使用 SGLang 0.5.12.post1 时，推理端即使收到了 ``input_ids``，也可能对历史回复重新分词。请逐个核对 token ID，只比较总长度可能漏掉差异。
   - 如果回复中出现模型配置里保留的图片或视频占位符 ID，Session Server 会丢弃该组，避免 Actor 将回复中的 token 当作视觉特征处理。

选择路由策略
------------

通过 ``rollout.router.policy`` 指定 Router 的实例分配策略。``cache_aware`` 并不总是负载均衡的最优选择：如果各任务的 prompt 共享相同的长系统指令前缀（例如 Search-R1），前缀匹配会持续把新任务组发往最先缓存该前缀的单个服务，造成明显热点，而其余服务长期处于低负载。

- ``manual``\ （默认）：为每个组的首轮请求选择负载最低的实例，同组后续轮次固定发往同一实例。**所有 prompt 共享长前缀时应保持此默认项。**
- ``cache_aware``：按 KV cache 前缀匹配选择实例，仅适合不同任务组前缀差异较大的场景。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/async/session_server_router_load.png
   :align: center
   :width: 90%
   :alt: 对比 manual 与 cache_aware 路由策略下 12 个 rollout 实例并发请求分布的配对箱线图，展示 cache_aware 在实例 5 形成严重热点

   各 rollout 实例在 prefill 时的并发请求数分布（Qwen2.5-1.5B，12 实例，每步 64 × 4；箱体为 P25–P75，菱形为均值，须线为最小值到最大值）。``cache_aware`` 下共享前缀匹配使请求集中堆积到实例 5（均值 27.5、P75 达 56、峰值 79），其余 11 个实例均值仅 4.7–5.6；``manual`` 下 12 个实例负载保持均衡（均值 6.1–7.3、P75 仅 9–12、峰值 22–29）。

仅有单个 Rollout 实例时仍可运行，启动时会提示一条多经过一跳 Router 的 warning。

多节点部署
----------

- **网络访问控制：** Rollout 引擎监听 ``0.0.0.0`` 供跨节点 Router 访问。非本机请求仅放行 ``/generate``、``/health``、``/server_info`` 与 ``/model_info``，其余控制接口直接返回 HTTP 403（回环地址不受限）。

- **空闲连接保活：** 客户端必须先于服务端关闭空闲连接；配置校验会检查 ``keep_alive_s`` 与 ``engine_keep_alive_s``，通常保持默认值即可。

.. warning::

   执行 ``ray start`` 与启动 ``train.py`` 的两个 shell 中必须设置相同的 ``NCCL_IB_HCA``，因为 RLinf 会把 ``train.py`` 的环境变量同步到各 Worker。

.. _dynamic-rollout-scaling:

动态扩缩容 Rollout
------------------

生成成为瓶颈时，你可以在不重启训练、不中断在线采样的情况下，把新的 rollout 实例扩容到空闲 GPU 或新加入的 Ray 节点，也可以在需要回收 GPU 时把实例缩容下线。只要开启了 session server 与共享 SGLang Router，即可使用动态扩缩容。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/dynamic_rollout_scaling_zh.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: 不重启训练的动态 Rollout 热扩缩容架构图，展示主节点扩缩容控制与弹性 Worker 组、存量推理池与新实例后台预热、SGLang Router 动态挂接以及 Actor 步骤边界原子同步窗口

   跨控制面、推理服务池与 Actor 权重同步窗口的零中断动态扩缩容流程。

工作机制
~~~~~~~~

扩容拆分为后台预热与步骤边界原子切换，存量推理不会因为等待新实例加载模型而停顿：

1. **后台异步预热。** 校验目标 GPU 空闲且并发上限合法后，Runner 扩容 rollout worker 组并在后台启动 SGLang 加载模型；预热期间训练与存量采样照常运行。如果预热出现显存不足或其他异常，系统只回滚新增 worker，不影响训练主进程。
2. **同步窗口原子接入。** 预热完成后，Runner 在下一个权重同步窗口完成切换：先只暂停存量活跃实例，再按最小负载把新实例分片追加到各 Actor（存量 P2P 映射与通信组保持不变），随后一次性把最新权重推送给存量与新实例，并恢复存量实例生成。
3. **路由注册与并发放开。** 新实例对齐权重版本后，Runner 把新服务地址注册进共享 SGLang Router，同时按需更新 Rollout Buffer 的在途与缓冲上限，新任务组随即调度到扩容后的 GPU 上。

缩容在下一个步骤边界按对称流程执行：先从 Router 摘除目标实例地址，等待在途请求排空或超时中止，再从 Actor 摘除对应权重同步目标，最后停止并销毁 worker、释放 GPU 供后续复用。系统始终至少保留 1 个活跃 rollout 实例。

开启与触发方式
~~~~~~~~~~~~~~

在异步 session server 配置中开启控制文件：

.. code-block:: yaml

   runner:
     enable_dynamic_rollout_scaling: true
     # 可选：自定义控制文件路径，默认位于 <output_dir>/<experiment_name>/rollout_scale_control.json
     rollout_scale_control_file: ./logs/my_run/rollout_scale_control.json

训练运行期间，直接对同一个控制文件下发扩容、缩容或状态查询命令：

.. code-block:: bash

   # 在空闲 GPU 2、3 上新增 1 个 TP2 rollout 实例，并调高在途并发上限
   python -m rlinf.elastic.rollout_scaler scale-out \
     --control-file ./logs/my_run/rollout_scale_control.json \
     --gpus 2,3 --max-inflight 24

   # 在新加入 Ray 集群的节点上扩容 2 个 TP2 实例（节点由集群自动发现）
   python -m rlinf.elastic.rollout_scaler scale-out \
     --control-file ./logs/my_run/rollout_scale_control.json \
     --gpus 8,9 --gpus 10,11

   # 在下一个步骤边界排空并下线实例 2
   python -m rlinf.elastic.rollout_scaler scale-in \
     --control-file ./logs/my_run/rollout_scale_control.json \
     --instances 2 --drain-timeout 30 --max-inflight 16

   # 查看当前活跃实例、预热进度与历史扩缩容记录
   python -m rlinf.elastic.rollout_scaler status \
     --control-file ./logs/my_run/rollout_scale_control.json

每个 ``--gpus`` 参数对应一个新增 rollout 进程的全局 GPU 编号列表，GPU 数量需与单个 rollout 进程配置一致。训练启动后新加入 Ray 集群的节点会被自动发现，无需手动刷新。

监控与配置参考
--------------

.. _session-server-metrics:

监控指标
~~~~~~~~

每步在 ``rollout/session_server/`` 下上报（计数与耗时为单步统计，字节数与队列长度为瞬时快照）：

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 指标
     - 观察要点
   * - ``forward_count``、``forward_time_total_s``、``forward_time_avg_s``
     - 单步转发请求数及总/平均耗时（仅 ``forward_count > 0`` 时上报平均耗时）。
   * - ``prefix_continuous``、``prefix_rewritten``、``prefix_underreported``
     - 前缀连续性。``prefix_underreported`` 应始终为 0；token-ID Agent 的 ``prefix_rewritten`` 应为 0（Chat Agent 可能不为 0）。
   * - ``payload_write_failed``
     - 因 payload 写入失败作废的组数（应始终为 0）。
   * - ``pending_payload_bytes``
     - 在途写入字节数。长期接近 ``max_pending_payload_bytes`` 时，调大该上限或增加 ``num_servers`` / ``payload_shards``。
   * - ``retained_history_bytes``、``media_store_bytes``
     - 活跃多模态会话暂存的历史上下文与内容寻址 ``/media/<sha256>`` 图像缓存字节数（会话关闭或作废后应归零）。
   * - ``payload_queued_groups``、``payload_queued_bytes``
     - 队列中待拉取的数据。``payload_queued_groups`` 应与 ``rollout/buffer/size`` 基本一致，差值持续扩大说明存在未释放数据。
   * - ``chat_reasoning_responses``、``chat_tool_call_responses``、``chat_tool_call_parse_failed``
     - 解析出推理内容、工具调用及解析失败的 chat completions 响应数。
   * - ``rollout/active_instances``
     - 每步处于活跃服务状态的 rollout 实例数（动态扩缩容生效后随之变化）。

配置与限制
~~~~~~~~~~

.. dropdown:: 校验纯文本轨迹

   仅使用 ``generate`` 传入纯文本 token ID 的 Agent 可以开启 ``session_server.verify_assembly=true``。Actor 会在训练前将组装结果与直连 channel 的结果逐字段比对，发现差异时报告字段名。校验会降低吞吐，建议仅在首次接入时运行几步。

.. dropdown:: 完整配置参考（session_server 与 rollout.router）

   ``session_server``：

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - 配置项
        - 默认值
        - 说明
      * - ``enable``
        - ``False``\ （Agentic）/ ``True``\ （具身 SGLang）
        - 开启 session server 数据面（具身 SGLang 任务省略时自动开启，且须保持为 ``True``）。
      * - ``transport``
        - ``http``\ （Agentic）/ ``channel``\ （具身）
        - 调用方传输方式：Agentic 与 ``/v1/chat/completions`` 须使用 ``http``；具身任务须使用 ``channel``。
      * - ``num_servers``
        - ``1``\ （Agentic）/ ``null``\ （具身）
        - session server 实例数量，按轮询分布到各 rollout 节点；设为 ``null`` 时每个 rollout 节点启动 1 个实例。
      * - ``node_group``
        - ``null``
        - 可选的 Ray node group 名称，用于限定 session server 的节点放置范围。
      * - ``payload_shards``
        - ``1``
        - 每个 server 的 payload channel 进程数；写入出现 CPU 瓶颈时调大。
      * - ``port``
        - ``8030``
        - 起始端口（第 ``i`` 个 server 使用 ``port + i``）。
      * - ``generate_timeout_s``
        - ``600``
        - 单次转发超时（含权重同步暂停）；超时终止训练。
      * - ``max_concurrent_requests``
        - ``null``
        - 具身 SGLang 任务的单 server 编码与后端 HTTP 并发上限（``>= 1``；设为 ``null`` 时按 rollout worker 数量与数据并行度自动计算，至少为 2）。Agentic 任务不使用此项，并发由 ``rollout_buffer.max_inflight_groups`` 控制。
      * - ``http_max_retries`` / ``http_retry_backoff_s``
        - ``0``\ （训练）/ ``5``\ （评测）；``1.0`` 秒
        - 具身后端 HTTP 请求的重试次数与退避间隔；RL 训练保持 ``http_max_retries: 0``。
      * - ``per_task.<task>.generate_timeout_s``
        - ``generate_timeout_s``
        - 按任务覆盖上述超时。
      * - ``payload_put_timeout_s``
        - ``300``
        - 单次 payload 写入超时；超时作废该组。
      * - ``max_pending_payload_bytes``
        - 512 MiB
        - 后台写入反压预算；超过后回复需等待写入完成以限制内存。
      * - ``keep_alive_s``
        - ``5``
        - session server 空闲连接保活秒数（整数）。
      * - ``engine_keep_alive_s``
        - ``120``
        - 推理服务空闲连接保活秒数（须大于 Router 的 50 秒连接池超时）。
      * - ``verify_assembly``
        - ``False``
        - 逐项比对纯文本轨迹与直连 channel 的组装结果。
      * - ``topk_log_probs``
        - ``0``
        - 为 Agentic score centering 采集的每 token top-K 候选对数概率数量（``0`` 表示不采集）。
      * - ``chat_template_kwargs``
        - ``{}``
        - 固定传给 ``/v1/chat/completions`` 模板的参数（如 ``clear_thinking``）。
      * - ``use_media_urls``
        - ``True``
        - 通过内容寻址的 ``GET /media/<sha256>`` URL 提供历史多模态帧（配合 ``rollout.sglang.mm_preprocess_cache_size_mb`` 与 ``trust_mm_content_hashes: True`` 可在共享 SGLang Router 路径下实现 O(1) 跨轮预处理缓存命中）。
      * - ``max_media_store_bytes``
        - 8 GiB
        - 内容寻址 ``/media/<sha256>`` 图像缓存的内存上限（正整数，单位字节；设为 ``null`` 不限制）。新增图像超出上限时返回 HTTP 503。
      * - ``topk_log_probs``
        - ``0``
        - 大于 ``0`` 时从 SGLang 采集并记录逐 token top-K 候选 logprob（供 score centering 使用）。

   采样侧 payload 落盘由 ``rollout_buffer.persist_dir``\ （默认 ``null``，纯内存零磁盘 I/O）与 ``rollout_buffer.persist_shared_fs``\ （默认 ``True``，Actor 直接读取落盘文件；节点本地盘设为 ``False``，由采样侧 Payload Channel Worker 按需读取并发送）控制。

   ``rollout.router``\ （与 :doc:`SGLang 服务与路由 <sglang_server>` 中的 ``router_server_args`` 相互独立）：

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - 配置项
        - 默认值
        - 说明
      * - ``enable``
        - ``True``\ （Agentic）/ ``False``\ （具身）
        - 是否启动共享 SGLang Router（Agentic 任务须保持为 ``True``；具身任务开启时需安装包含具身路由支持的 Router 版本）。
      * - ``type``
        - ``sglang``
        - Router 后端类型（须为 ``sglang``）。
      * - ``node_group``
        - ``null``
        - 可选的 Ray node group 名称，用于限定 Router 的节点放置范围。
      * - ``policy``
        - ``manual``\ （Agentic）/ ``round_robin``\ （具身）
        - Agentic 支持 ``manual`` 或 ``cache_aware``；具身支持 ``round_robin``、``random``、``manual`` 或 ``cache_aware``。
      * - ``assignment_mode``
        - ``min_load``
        - ``manual`` 为新组选择引擎的策略。
      * - ``request_timeout_secs``
        - ``1800``\ （Agentic）/ ``600``\ （具身）
        - Router 请求超时（须 ``>=`` 所有 generate 超时）。
      * - ``max_idle_secs``
        - ``600``
        - 组最后一次请求后，Router 保留组与引擎绑定关系的时长。
      * - ``disable_health_check``
        - ``True``
        - 须保持 ``True``\ （Router 健康检查会触发 token 生成）。
      * - ``disable_retries``
        - ``True``
        - 禁止 Router 静默重发请求。

.. dropdown:: 当前限制

   .. list-table::
      :header-rows: 1
      :widths: 28 72

      * - 维度
        - 限制说明
      * - Runner 与后端
        - Agentic 任务仅支持异步 Runner、Megatron 或 FSDP Actor 与 SGLang Server 后端（具身 SGLang 训练与评测通过 ``transport: channel`` 运行在同步 RL 与独立评测 Runner 中）；接入自定义 Runner 见 :ref:`在其他 Runner 中复用数据面 <session-server-custom-runner>`。
      * - 多模态 Actor
        - 内置多模态 session server 训练支持 FSDP Actor 与 Megatron-Bridge Qwen3-VL / Qwen3.5-VL Actor（解冻视觉模块时需设 ``actor.optim.overlap_grad_reduce: False``）；其他 Megatron 模型在收到多模态 payload 时会直接报错退出。
      * - 流式输出
        - 不支持逐 token 流式返回：``stream: true`` 时整轮结果以单个 chunk 返回，随后发送 ``[DONE]``。
      * - Chat 参数
        - 不支持 ``tool_choice: required``、指定函数与 ``response_format``，且忽略 ``seed``。
      * - 组装校验
        - ``session_server.verify_assembly`` 仅支持通过 ``generate`` 发送纯文本 token ID 的 Agent，开启后拒绝 chat completions 与多模态请求。
      * - 额外字段与日志
        - 仅允许 ``extra_fields_train``；``agentloop.print_outputs`` 仅在开启 ``verify_assembly`` 时生效。
      * - 容错
        - 任一 session server 异常退出时训练直接结束，不自动重启。

相关扩展
--------

- **接入外部黑盒 Agent：** 参见 :doc:`黑盒 Agent </rst_source/extending/openai_agent>`，将 ``AsyncOpenAI`` 直接指向 ``/sessions/<session id>/v1/chat/completions``。
- **在其他 Runner 中复用数据面：** 如需在内置异步 Runner 之外的自建 Runner 中编排 session server，参见 :ref:`在其他 Runner 中复用数据面 <session-server-custom-runner>`。

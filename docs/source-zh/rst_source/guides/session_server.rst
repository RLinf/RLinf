Session Server
==============

Session Server 在 rollout 节点保存多轮 Agent 轨迹。节点 0 上的 Buffer Worker 只接收组元数据，Actor 取回各轮输入、回复和 logprob 后组装训练序列。Session Server 通过共享 Router 或直连地址代理 HTTP 推理服务，并提供兼容 OpenAI 的 ``/v1/chat/completions`` 接口。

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
     - Agentic 任务在 rollout 节点上启动 HTTP session server、每个服务对应的 payload channel 以及可选的共享 Router；具身 SGLang 任务通过 RLinf channel（``transport: channel``，不启动 HTTP 服务）运行 session server，Router 按需启用。

开启与启动
----------

以下配置说明面向 **Agentic** 任务（具身 SGLang 训练与评测默认自动通过 ``transport: channel`` 启用 session server）。在异步 Agentic 配置中添加：

.. code-block:: yaml

   session_server:
     enable: true

Agentic 任务启动校验要求开启异步模式（``runner.async_mode: true``）、HTTP 传输（``session_server.transport: http``）、server 模式推理后端（``backend_type: server``）、``retract`` 或 ``in_place`` 暂停模式，且关闭自动调度。

SGLang 会话需要使用停止字符串或设置最少生成 token 数时，请开启 ``rollout.detokenize: true``。关闭反分词后，SGLang 会话会忽略配置中的 ``min_new_tokens``，并拒绝在单轮请求中将其设为正数。此时可用 ``stop_token_ids`` 指定停止条件。

托管的 vLLM 服务始终启用分词器。即使设置 ``rollout.detokenize: false``，配置中的 ``stop`` 和 ``min_new_tokens`` 仍然生效。

vLLM 使用 ``rollout.pause_mode: in_place`` 时，暂停的请求在权重更新后会继续使用旧权重计算的 KV 缓存。如需重新计算，请使用 ``retract``。

后端支持
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - 能力项
     - SGLang（``server``）
     - vLLM 0.34.0（``server``，CUDA 13）
   * - **安装命令**
     - ``rlinf install agentic``\ （含 ``sglang_router``）
     - ``rlinf install agentic --engine vllm --vllm 0.34.0``
   * - **Actor 后端**
     - Megatron 或 FSDP
     - FSDP（``algorithm.kl_beta: 0``、``algorithm.reinpp_kl_beta: 0``）
   * - **Agent 接口**
     - token-ID ``generate``、多模态轮次与 OpenAI ``/v1/chat/completions``
     - 仅 token-ID 纯文本 ``generate``\ （使用默认 ``agentloop.agentic_tokenizer``）
   * - **请求路由**
     - 共享 SGLang Router（``rollout.router.enable: true``）
     - 直连推理服务地址（``rollout.router.enable: false``）
   * - **部署与权重同步**
     - 训推分离；RLinf P2P 权重同步
     - 训推分离（NCCL WTE）或单机 TP=PP=1 共置（CUDA IPC WTE）；单个实例须位于同一节点内
   * - **Rollout logprob**
     - 完整支持，包括 ``topk_log_probs``
     - 须设 ``topk_log_probs: 0``；策略温度为 ``1.0`` 时可逐轮覆盖采样参数，其余 ``[0.01, 2]`` 取值须保持温度一致且关闭截断、惩罚与 token 屏蔽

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

在 CUDA 13 上使用 vLLM 0.34.0 时，``examples/agent/searchr1/config/train_qwen2.5_fsdp_async_vllm.yaml`` 从上述基础配置 ``train_qwen2.5_fsdp_async_session_server.yaml`` 继承 GPU 分配、模型和数据路径以及检索服务地址。

先在基础配置中将 ``rollout.model.model_path`` 和 ``data.train_data_paths`` 里的 ``/path/to/...`` 占位符分别替换为模型目录和训练文件路径。将 ``tools.search.server_addr`` 设为检索服务地址（如 ``localhost:8000``），再启动训练。

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_fsdp_async_vllm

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
     - session server、推理引擎、可选 Router 与 payload channel（直到 Actor 拉取）

每个组依次经过四个步骤：

1. **建立会话：** Agent Loop 为每条轨迹打开一个 session，同组全部 session 固定路由到同一个 session server。

2. **生成记录：** session server 将每轮请求转发到推理后端，记录 token、logprob 与权重版本，先回复 Agent，再在后台写入 payload channel。

3. **结束会话：** Agent Loop 关闭轨迹、上报 reward，并记录每轮保留的 token 长度（例如 Search-R1 在 ``</search>`` 处截断）。

4. **组装训练样本：** 整组完成后元数据发往 Buffer Worker；交付时 Actor 按引用拉取 payload 并组装训练序列。

暂停、恢复与权重同步等控制调用不经过 Router，由 Rollout Worker 协调暂停窗口，权重直接从 Actor 同步到各推理引擎。

vLLM 训推分离时，RLinf 按完整的 Rollout 实例分配发送任务，每个实例由一个 FSDP Actor rank 负责。每个发送端建立独立的 NCCL 通信组，把全部权重逐桶广播给所负责实例的所有模型 rank。所有 FSDP rank 都参与权重聚合和错误检查，包括没有分到实例的 rank。

例如，2 个 Actor rank 更新 3 个 TP=2 的实例时，Actor 0 负责实例 0 和 1，Actor 1 同时更新实例 2。每个实例的两个 TP rank 接收同一次广播。只有一个实例时，仍由 Actor 0 发送。

.. note::

   **故障语义：** 仅连不上 Router 或推理服务时才会重试（请求尚未到达引擎）。单次 payload 写入失败或超时只会作废并丢弃当前组；generate 超时、引擎中止或 payload channel 崩溃会直接终止训练。

.. _session-server-images:

在自定义 Agent 中逐轮传图
-------------------------

使用 FSDP 或 Megatron-Bridge Qwen3-VL / Qwen3.5-VL Actor 与 HTTP Session Server 时，从首轮起调用 ``generate_multimodal``，即使首轮只有文字。每轮只发送新增的 ``text`` 和新图 ``image_data``。Session Server 会保留历史图片和回复。保持 ``session_server.verify_assembly=false``。

多轮训练建议使用 SGLang 0.5.22，每轮同时传入新增文本的 ``input_ids``。这样 Session Server 可以直接复用模型生成的 token ID。每张图只放一个图片占位符，无需自行展开。

如果 Agent 没有分词器，可以省略 ``input_ids``，只传本轮新增的 ``text``。Session Server 会编码新增文本并拼接到历史生成 token ID 之后，保留前几轮回复的原始 token ID。需要读取解码后的回复文本时，开启 ``rollout.detokenize=true``。黑盒 OpenAI Agent 发送 Base64 ``image_url`` 消息时，参见 :doc:`黑盒 Agent </rst_source/extending/openai_agent>`。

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

.. _session-server-disk-offload:

将大 payload 落盘
-----------------

多轮图文轨迹或大体积逐 token 张量在缓冲区堆积时，容易撑满 rollout 节点内存。设置 ``session_server.disk_offload.dir`` 后，排队内存超过水位线的大块数据会自动落盘：

.. code-block:: yaml

   session_server:
     enable: true
     disk_offload:
       dir: /mnt/shared/rlinf_offload

单 server 排队与在途数据低于 ``session_server.disk_offload.max_memory_bytes`` 时，轨迹留在 payload channel 内存中；超过上限后，session server 会在后台将不小于 ``session_server.disk_offload.min_offload_bytes`` 的图像、top-K logprob 表与张量写入按组隔离的临时文件，运行中的组跨过上限时也能中途切换。Actor 消费释放足够内存后，后续轮次自动回到内存路径。

按集群存储条件选择对应模式：

- **共享文件系统**\ （``shared_storage: true``\ ，默认）：rollout、Actor 与 Buffer Worker 所在节点挂载同一目录（如 Lustre 或 GPFS）。Actor 直接读盘并在消费后删除，Buffer Worker 直接删除丢弃的组。
- **本地盘**\ （``shared_storage: false``）：写入 rollout 节点本地盘（如 NVMe）。Actor 从 rollout 侧 session server 拉取数据并在读取后删除，Buffer Worker 通过 HTTP 删除丢弃的组。

设置 ``disk_offload.compression`` 为 ``"lz4"`` 或 ``"zstd"`` 可压缩落盘体积，设置 ``disk_offload.max_disk_bytes`` 可按单 server 限制实时磁盘占用并施加反压。完整配置见下文参考，磁盘占用监控见 :ref:`session-server-metrics`。

选择路由策略
------------

启用共享 Router 后，通过 ``rollout.router.policy`` 指定 Router 的实例分配策略。``cache_aware`` 并不总是负载均衡的最优选择：如果各任务的 prompt 共享相同的长系统指令前缀（例如 Search-R1），前缀匹配会持续把新任务组发往最先缓存该前缀的单个服务，造成明显热点，而其余服务长期处于低负载。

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

- **网络访问控制（SGLang）：** Rollout 引擎监听 ``0.0.0.0`` 供跨节点 Router 访问。非本机请求仅放行 ``/generate``、``/health``、``/server_info`` 与 ``/model_info``，其余控制接口直接返回 HTTP 403（回环地址不受限）。

- **网络访问控制（vLLM）：** 单机只监听回环地址，多机 NCCL 部署时各服务监听本机 Ray 节点 IP，按 TCP 对端 IP 控制访问。本机请求不受限，暂停或恢复生成、查询权重版本仅限本机操作。所有远端主机都能访问 ``/v1/completions``，每个服务只接受负责该实例的 Actor rank 所在节点发来的远程权重更新。

- **空闲连接保活：** 客户端必须先于服务端关闭空闲连接；配置校验会检查 ``keep_alive_s`` 与 ``engine_keep_alive_s``，通常保持默认值即可。

.. warning::

   执行 ``ray start`` 与启动 ``train.py`` 的两个 shell 中必须设置相同的 ``NCCL_IB_HCA``，因为 RLinf 会把 ``train.py`` 的环境变量同步到各 Worker。

   启用 vLLM 权重传输时请在隔离网络的可信主机上运行：权重传输会开启 vLLM 开发接口，CUDA IPC 会接收序列化 Python 对象，且对端 IP 过滤按主机粒度授权。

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
   * - ``offloaded_bytes``、``offloaded_blobs_count``
     - 设置 ``session_server.disk_offload.dir`` 后，单步写入磁盘的字节数与落盘数据块数。
   * - ``offloaded_disk_bytes``、``offloaded_groups_active``
     - 磁盘上实时占用的字节数与活跃落盘组文件数；缓冲排空后两者均应归零。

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
        - 推理服务的 HTTP 空闲连接保活时长（整数秒）。直连 vLLM 等推理服务时，须大于 4 秒。通过 SGLang Router 转发时，须大于 ``rollout.router.pool_idle_timeout_secs``\ （默认 50 秒）。
      * - ``verify_assembly``
        - ``False``
        - 逐项比对纯文本轨迹与直连 channel 的组装结果。
      * - ``topk_log_probs``
        - ``0``
        - 为 Agentic score centering 采集的每 token top-K 候选对数概率数量（``0`` 表示不采集，vLLM 要求设为 ``0``）。
      * - ``chat_template_kwargs``
        - ``{}``
        - 固定传给 ``/v1/chat/completions`` 模板的参数（如 ``clear_thinking``）。
      * - ``use_media_urls``
        - ``True``
        - 通过内容寻址的 ``GET /media/<sha256>`` URL 提供历史多模态帧（配合 ``rollout.sglang.mm_preprocess_cache_size_mb`` 与 ``trust_mm_content_hashes: True`` 可在共享 SGLang Router 路径下实现 O(1) 跨轮预处理缓存命中）。
      * - ``max_media_store_bytes``
        - 8 GiB
        - 内容寻址 ``/media/<sha256>`` 图像缓存的内存上限（正整数，单位字节；设为 ``null`` 不限制）。新增图像超出上限时返回 HTTP 503。
      * - ``max_image_cache_bytes``
        - 2 GiB
        - 每个 Actor 进程读侧多模态图像预处理 CPU LRU 缓存的字节上限（设为 ``0`` 禁用缓存，设为 ``null`` 不限制字节数）。可配置 ``data.pixel_dtype``\ （如 ``bf16`` 或 ``fp16``）将缓存与传输中的像素张量体积减半。
      * - ``merge_continuous_turns``
        - ``"auto"``
        - 将连续扩展前缀的多轮对话合并为一条训练序列：``"auto"`` 仅合并多模态轨迹，``True`` 合并所有连续轮次，``False`` 按轮次拆分训练。
      * - ``suppress_visual_special_tokens``
        - ``False``
        - 采样时对视觉特殊 token 施加 ``-100.0`` logit bias（与 ``algorithm.score_centering: true`` 及 ``session_server.verify_assembly: true`` 不兼容）。
      * - ``disk_offload.dir``
        - ``null``
        - 按组临时落盘文件的根目录（仅限 Agentic HTTP session server；设为 ``null`` 关闭落盘）。
      * - ``disk_offload.shared_storage``
        - ``True``
        - 设为 ``True`` 时在 rollout、Actor 与 Buffer Worker 所在节点共同挂载的共享文件系统上直接读写并删除；设为 ``False`` 时写入本地盘，通过 session server HTTP 端口拉取并删除。
      * - ``disk_offload.max_memory_bytes``
        - 4 GiB
        - 单个 server 触发落盘的内存水位线，单位字节（计入排队与在途数据；设为 ``0`` 时所有达到大小阈值的数据块立即落盘）。
      * - ``disk_offload.min_offload_bytes``
        - 64 KiB
        - 允许落盘的单个数据块或 top-K 表最小字节数；小于该值的数据留在内存中。
      * - ``disk_offload.max_disk_bytes``
        - ``0``
        - 单个 server 的实时落盘磁盘占用上限，单位字节（``0`` 表示不限制）；满盘时写入反压等待空间释放，超时后报错。
      * - ``disk_offload.io_threads``
        - ``4``
        - 单个 server 后台落盘写池与读控池各自使用的线程数（``>= 1``）。
      * - ``disk_offload.compression``
        - ``"none"``
        - 压缩算法：``"none"``、``"lz4"`` 或 ``"zstd"``\ （压缩后未变小时自动按原始字节存储）。

   ``rollout.router``\ （与 :doc:`SGLang 服务与路由 <sglang_server>` 中的 ``router_server_args`` 相互独立）：

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - 配置项
        - 默认值
        - 说明
      * - ``enable``
        - ``True``\ （Agentic）/ ``False``\ （具身）
        - 是否启动共享 SGLang Router（SGLang Agent 必须开启，vLLM 不启用；具身任务开启时需安装包含具身路由支持的 Router 版本）。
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
        - Agentic 任务使用异步 Runner，支持 SGLang 或 vLLM Server 后端（具身 SGLang 训练与评测通过 ``transport: channel`` 运行在同步 RL 与独立评测 Runner 中）；接入自定义 Runner 见 :ref:`在其他 Runner 中复用数据面 <session-server-custom-runner>`。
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
      * - payload 落盘
        - ``session_server.disk_offload.dir`` 仅支持 Agentic HTTP session server；落盘文件为临时数据，停止服务后自动清理。

相关扩展
--------

- **接入外部黑盒 Agent：** 参见 :doc:`黑盒 Agent </rst_source/extending/openai_agent>`，将 ``AsyncOpenAI`` 直接指向 ``/sessions/<session id>/v1/chat/completions``。
- **在其他 Runner 中复用数据面：** 如需在内置异步 Runner 之外的自建 Runner 中编排 session server，参见 :ref:`在其他 Runner 中复用数据面 <session-server-custom-runner>`。

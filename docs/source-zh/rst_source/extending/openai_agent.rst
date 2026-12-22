.. _session-server-openai-endpoint:

黑盒 Agent
==========

**黑盒 Agent** 指在 RLinf 之外独立编排、仅通过 OpenAI 兼容 API（``/v1/chat/completions``）调用模型的 Agent（例如基于 OpenAI SDK、AutoGen 或自有框架的已有 Agent）。开启 :doc:`Session Server <../guides/session_server>` 后，只需把客户端地址指向 RLinf 暴露的 OpenAI 接口，即可免重写接入并自动收集训练轨迹。

接入速览
--------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 项目
     - 说明
   * - 扩展点
     - 继承 ``MultiAgentLoopWorker`` 并覆写 ``run_session_trajectory(self, binding, input_ids, answer)``
   * - 接口地址
     - ``/sessions/<session id>/v1/chat/completions``\ （通过 ``self.session_proxy.session_base_url(...)`` 获取）
   * - 必需配置
     - ``session_server.enable: true``、``agentloop.agentic_tokenizer`` 与配套的 ``rollout.sglang.tool_call_parser``
   * - 前置条件
     - 已按 :doc:`Session Server <../guides/session_server>` 完成异步 Agentic 环境与服务配置

1. 配置 Tokenizer 与工具解析器
------------------------------

开启 Session Server，在 ``agentloop.agentic_tokenizer`` 指定模型族，并在 ``rollout.sglang.tool_call_parser`` 填对应的 SGLang 解析器（启动时校验匹配关系）：

.. code-block:: yaml

   session_server:
     enable: true
   agentloop:
     agentic_tokenizer: qwen     # Qwen3.5 填 qwen35；GLM-4.7 填 glm47；不解析工具调用填 default
   rollout:
     sglang:
       tool_call_parser: qwen25  # Qwen3.5 填 qwen3_coder；GLM-4.7 填 glm47；default 时省略

- 响应采用 OpenAI ``chat.completion`` 格式：带推理标记的模型（如 Qwen3、GLM-4.7）会将推理内容拆入 ``reasoning_content``，工具调用解析到 ``tool_calls``。
- 其他模型填 ``agentic_tokenizer: default``\ （仅渲染消息，不解析工具调用）；未设置 ``agentloop.agentic_tokenizer`` 时 chat 请求返回 HTTP 500。
- 多模态 Chat Agent 可以在用户消息的 ``image_url`` 中传入 Base64 ``data:`` 链接。Session Server 会自动探测对话模板中的图片占位 token（例如 Qwen-VL 的 ``<|vision_start|><|image_pad|><|vision_end|>``）；读侧多模态拼装目前支持 Qwen-VL 的 ``image_grid_thw`` 处理器。默认 ``session_server.merge_continuous_turns: "auto"`` 会把连续追加的轮次合并为一条训练序列；改写或删减历史消息则开启新序列。
- 为更多 ``image_grid_thw`` 处理器变体或自定义多模态适配开启发送前视觉长度校验时，用 ``rlinf.utils.multimodal.register_image_token_estimator``\ （或 ``RLINF_EXT_MODULE``）注册 ``(preprocessor_cfg: dict) -> Callable[[bytes], int]`` 构造函数。

2. 用 AsyncOpenAI 驱动轨迹
--------------------------

继承 ``MultiAgentLoopWorker`` 并覆写 ``run_session_trajectory``，在已打开的 session 上执行一条轨迹。基类自动管理 session 开关、reward 上报与失败组回收：

.. code-block:: python

   from openai import APIStatusError, AsyncOpenAI, BadRequestError

   from rlinf.workers.agent.agent_loop import GroupDiscarded, MultiAgentLoopWorker


   class MyChatAgentLoopWorker(MultiAgentLoopWorker):
       async def run_session_trajectory(self, binding, input_ids, answer):
           base_url = self.session_proxy.session_base_url(
               binding.group_id, binding.session_id
           )
           prompt = self.tokenizer.decode(input_ids, skip_special_tokens=True)
           messages = build_messages(prompt)  # 从已应用模板的文本中提取任务
           message, num_responses = None, 0

           async with AsyncOpenAI(
               base_url=base_url, api_key="EMPTY", max_retries=0
           ) as client:
               for _ in range(MAX_TURNS):
                   try:
                       response = await client.chat.completions.create(
                           model="policy", messages=messages, tools=TOOLS
                       )
                   except BadRequestError as exc:
                       if exc.code != "context_length_exceeded":
                           raise
                       break
                   except APIStatusError as exc:
                       if exc.status_code != 410:
                           raise
                       raise GroupDiscarded("group_discarded") from exc

                   num_responses += 1
                   message = response.choices[0].message
                   messages.append(message.model_dump(exclude_none=True))
                   if not message.tool_calls:
                       break
                   for call in message.tool_calls:
                       result = await run_tool(call)  # 调用已有工具或黑盒 Agent 步骤
                       messages.append(
                           {"role": "tool", "tool_call_id": call.id, "content": result}
                       )

           if num_responses == 0:
               raise GroupDiscarded("context_length_exceeded")
           reward = score((message.content or "") if message else "", answer)
           close_fields = {
               "extra_fields_train": {"idx_to_sub_traj": [0] * num_responses}
           }
           return None, close_fields, reward

客户端必须遵守的契约：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 规则
     - 说明
   * - 关闭客户端重试
     - 必须设 ``max_retries=0``；重发的请求会被重新采样，两次输出中只有一次参与训练。
   * - 处理 410 与超长错误
     - HTTP 410 表示该组已被 Session Server 丢弃（抛出 ``GroupDiscarded``）；``context_length_exceeded``\ （HTTP 400）表示 prompt 已超出 ``runner.seq_length``\ （用最后一轮打分，首轮即超长则丢弃整组）。
   * - 单 session 串行请求
     - 上一轮未结束前再发请求或 close 会返回 HTTP 409。
   * - Prompt 解码与额外字段
     - ``input_ids`` 已套用 chat 模板，``build_messages`` 需先从中提取任务文本；若 ``algorithm.loss_scales`` 含 ``agent_level``，需返回 ``idx_to_sub_traj``。

3. 启动与验证
-------------

参照 ``examples/agent/searchr1/train.py`` 在入口脚本中启动上述自定义 Agent Loop 类。

启动后在 ``rollout/session_server/`` 下核对关键指标（完整列表见 :ref:`监控指标 <session-server-metrics>`）：

- ``chat_reasoning_responses`` 与 ``chat_tool_call_responses`` 确认推理内容与工具调用正常解析。
- ``chat_tool_call_parse_failed`` 排查无法解析的 tool-call 输出块。
- ``prefix_rewritten`` 统计客户端改写历史消息（而非单纯追加消息）的轮次。

.. note::

   ``session_server.verify_assembly`` 仅支持 token-ID Agent Loop；使用 ``/v1/chat/completions`` 时请保持为 ``False``。

.. dropdown:: 前缀 Token 复用机制与拒绝参数

   为保持与引擎输出完全一致的 token 并命中前缀缓存，新请求延续上一轮前缀时，Session Server 会直接复用已存的历史 token：

   - **接续：** 仅渲染新增的 user/tool 消息并拼接到历史 token 后（若 ``clear_thinking: true``，新增 user 消息会触发整段重渲染）。从未回传过 ``reasoning_content`` 的普通客户端仍可正常复用；一旦客户端在同一会话中回传过推理内容，或开启了 ``session_server.strict_chat_prefix: true``，删减或修改早期推理内容就会断开前缀并完整重渲染，确保压缩后的上下文如实送给模型。
   - **重发：** 重复发送上一轮请求时自动回退上一轮（放弃的轮次留在 payload 中，不参与训练）。
   - **改写：** 修改历史消息（包括 ``tool_call_id``、工具 ``name``、JSON 标量类型或图片顺序）时整段重渲染，计入 ``prefix_rewritten``\ （以及 :ref:`监控指标 <session-server-metrics>` 中对应的 ``chat_prefix_*`` 计数），并开启新的训练段。
   - **保留截断原因：** 在请求体中传入 ``preserve_finish_reason: true``，可在输出撞到长度上限时保留 ``finish_reason: "length"``，避免被截断前解析出的工具调用覆盖。

   以下不受支持的 OpenAI 请求参数会返回 HTTP 400：

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - 参数
        - 拒绝条件
      * - ``n``
        - 大于 1
      * - ``temperature``、``top_p``、``top_k``
        - 与配置值不一致
      * - ``tool_choice``
        - 非 ``auto`` 或 ``none``
      * - ``response_format``
        - 任何取值（暂不支持）
      * - ``chat_template_kwargs``
        - 与配置值不一致
      * - ``preserve_finish_reason``
        - 非布尔值（仅允许 ``true``、``false`` 或省略）
      * - ``image_url``
        - 使用 ``http`` / ``https`` 链接（仅支持 Base64 ``data:`` 链接）
      * - ``messages``
        - 视觉语言模型检查点的消息文本中直接包含视觉特殊 token

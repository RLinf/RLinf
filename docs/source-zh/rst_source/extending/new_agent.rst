白盒 Agent
==========

**白盒 Agent** 指把多轮交互与工具调用逻辑直接写在 RLinf 内，可精确控制每轮提示词、工具解析与 token 损失掩码（例如 Search-R1 或自定义标签工具 Agent）。本指南以计算器（``<calc>...</calc>``）为例，依次实现工具解析器、``ToolWorker``、``AgentLoopWorker`` 并接入训练。

接入速览
--------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - 组件
     - 扩展点
     - 职责
   * - 工具解析器
     - ``@register_toolcall_parser``
     - 从模型输出文本中提取工具名和参数；无调用时返回空列表以结束轨迹。
   * - ``ToolWorker``
     - 继承 ``ToolWorker``
     - 在独立进程中接收工具请求并回传结果，避免 I/O 或沙箱阻塞推理。
   * - ``AgentLoopWorker``
     - 继承 ``AgentLoopWorker``
     - 控制单条轨迹的多轮生成、工具调用、长度预算与 token 损失掩码。

整体调用流程
------------

``AgentRunner`` 负责创建 Channel 并驱动完整训练循环；开发者只需实现图中高亮的 ``AgentLoopWorker`` 与 ``ToolWorker``，其余组件（Rollout、Reward / Actor）均由框架内置接管。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/white_box_agent_flow_zh.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: AgentRunner 完整训练流程中的调用关系，突出 AgentLoopWorker 与 ToolWorker 的自定义接口和 Channel 交互

   AgentRunner 训练调用流程与需自定义的 AgentLoopWorker、ToolWorker 接口。

1. 解析工具调用
---------------

用 ``@register_toolcall_parser("calc")`` 注册解析器类，并实现异步 ``__call__(response_text)`` 返回 ``(普通文本, 工具请求列表)``。在 ``rlinf/agents/tool_call/parsers.py``\ （或外部扩展包）中添加：

.. code-block:: python

   import re

   from rlinf.agents.tool_call.schema import ToolRequest
   from rlinf.algorithms.registry import register_toolcall_parser


   @register_toolcall_parser("calc")
   class CalcToolCallParser:
       def __init__(self) -> None:
           self.pattern = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)

       async def __call__(self, response_text: str) -> tuple[str, list[ToolRequest]]:
           matches = self.pattern.findall(response_text)
           if not matches:
               return response_text, []
           requests = [
               ToolRequest(name="calc", arguments={"expression": match.strip()})
               for match in matches
           ]
           content = self.pattern.sub("", response_text)
           return content, requests

.. dropdown:: 在本地 CPU 上快速验证解析器

   .. code-block:: bash

      python -c '
      import asyncio, re
      from rlinf.agents.tool_call.schema import ToolRequest
      from rlinf.algorithms.registry import get_toolcall_parser, register_toolcall_parser

      @register_toolcall_parser("calc")
      class CalcToolCallParser:
          async def __call__(self, response_text: str):
              pat = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)
              matches = pat.findall(response_text)
              return pat.sub("", response_text), [
                  ToolRequest(name="calc", arguments={"expression": m.strip()}) for m in matches
              ]

      print(asyncio.run(get_toolcall_parser("calc")("Compute <calc>6 * 7</calc> please.")))
      '

2. 实现 ToolWorker
------------------

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - 方法
     - 必需
     - 说明
   * - ``start_server()``
     - 是
     - 启动后台异步循环，从输入通道读取工具请求、执行后按原会话 ID 写回输出通道。
   * - ``stop_server()``
     - 是
     - 训练结束时取消后台循环并释放外部连接或沙箱资源。
   * - ``init_worker()``
     - 可选
     - 基类已保存输入与输出通道，仅需初始化额外客户端时再覆写。

单次工具执行若发生异常，应捕获并返回失败响应，避免模型非法输出中断训练；需要跨轮保持状态时（``has_session=True``），再额外处理会话创建与销毁请求。

代码示例
~~~~~~~~

在 ``rlinf/agents/calc/calc_tool_worker.py`` 中实现计算器工具：

.. code-block:: python

   import ast
   import asyncio
   import operator

   from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
   from rlinf.workers.agent.tool_worker import ToolWorker

   _OPS = {
       ast.Add: operator.add,
       ast.Sub: operator.sub,
       ast.Mult: operator.mul,
       ast.Div: operator.truediv,
   }


   def _safe_eval(expr: str) -> float:
       def _eval(node: ast.AST) -> float:
           if isinstance(node, ast.Expression):
               return _eval(node.body)
           if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
               return float(node.value)
           if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
               return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
           raise ValueError(f"Unsupported expression: {expr}")

       return _eval(ast.parse(expr, mode="eval"))


   class CalcToolWorker(ToolWorker):
       def __init__(self) -> None:
           super().__init__()
           self._task: asyncio.Task | None = None

       def start_server(self) -> None:
           loop = asyncio.get_running_loop()
           self._task = loop.create_task(self._process_requests())

       def stop_server(self) -> None:
           if self._task and not self._task.done():
               self._task.cancel()

       async def _process_requests(self) -> None:
           while True:
               request: ToolChannelRequest = await self.input_channel.get(
                   async_op=True
               ).async_wait()
               try:
                   value = _safe_eval(request.tool_args["expression"])
                   response = ToolChannelResponse(success=True, result=str(value))
               except Exception as exc:
                   response = ToolChannelResponse(success=False, result=f"Error: {exc}")
               await self.output_channel.put(
                   response, key=request.session_id, async_op=True
               ).async_wait()

调用流程
~~~~~~~~

1. **注入通道：** 启动前，Runner 为每个工具组创建专属输入通道与共享输出通道，通过 ``init_worker()`` 交给 ``ToolWorker``。

2. **后台监听：** 进入训练循环前，Runner 调用 ``start_server()`` 启动请求消费协程。

3. **收发请求：** Rollout 期间，Agent 循环发送工具请求到输入通道；``ToolWorker`` 计算完毕后用相同的 ``session_id`` 写回输出通道，自动路由回发起方。

4. **退出清理：** 训练结束时，Runner 调用 ``stop_server()`` 停止后台任务。

HTTP 工具与带会话状态的工具可分别参考 ``rlinf/agents/searchr1/search_tool_worker.py`` 与 ``rlinf/agents/rstar2/rstar2_agent_loop.py``。

3. 实现 AgentLoopWorker
-----------------------

.. note::

   开启动态批次（``is_dynamic_rollout_batch: True``）或异步训练时，改继承 ``MultiAgentLoopWorker``\ （参考 ``rlinf/agents/searchr1/searchr1_agent_loop.py``）。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 12 60

   * - 方法
     - 必需
     - 说明
   * - ``generate_llm_response()``
     - 是
     - 调用基类 ``self.generate()`` 获取一轮模型输出，并把模型 token 掩码设为 ``1``。
   * - ``generate_tool_response()``
     - 是
     - 解析工具标签并调用 ``self.tool_call()``，编码结果后把工具 token 掩码设为 ``0``；无工具调用时返回 ``False`` 结束轨迹。
   * - ``pre_process()``
     - 可选
     - 初始化单条轨迹的跨轮上下文（如轮次计数、会话 ID）。
   * - ``post_process()``
     - 可选
     - 轨迹结束后做收尾（如释放会话或补充自定义字段）。

实现中可直接复用三个基类能力：``self.generate()``\ （请求推理）、``self.tool_call()``\ （调用工具）和 ``self.get_tool_response_ids()``\ （套用对话模板编码工具输出）。

代码示例
~~~~~~~~

在 ``rlinf/agents/calc/calc_agent_loop.py`` 中实现多轮循环：

.. code-block:: python

   import asyncio
   from typing import Any

   from omegaconf import DictConfig

   from rlinf.utils.placement import ModelParallelComponentPlacement
   from rlinf.workers.agent.agent_loop import AgentLoopWorker


   class CalcAgentLoopWorker(AgentLoopWorker):
       def __init__(self, cfg: DictConfig, placement: ModelParallelComponentPlacement) -> None:
           super().__init__(cfg, placement)
           self.max_prompt_len = int(cfg.data.max_prompt_length)
           self.max_resp_len = max(1, int(cfg.runner.seq_length) - self.max_prompt_len)
           self.max_turns = int(cfg.agentloop.get("max_turns", 3))
           assert self.toolcall_parser is not None, "Set agentloop.toolcall_parser."

       def pre_process(self, prompt_ids: list[int]) -> dict[str, Any]:
           return {"turns": 0}

       async def generate_llm_response(
           self, generate_context, trace_prints, problem_prompt_ids, turn_prompt_ids
       ):
           remaining = self.max_resp_len - (len(turn_prompt_ids) - len(problem_prompt_ids))
           if remaining <= 0 or generate_context["turns"] >= self.max_turns:
               return False, [], [], ([] if self.return_logprobs else None), ""

           result = await self.generate(
               turn_prompt_ids, sampling_params={"max_new_tokens": remaining}
           )
           response_ids = result["output_ids"][:remaining]
           response_mask = [1] * len(response_ids)
           response_logprobs = (
               result["logprobs"][: len(response_ids)] if self.return_logprobs else None
           )
           generate_context["turns"] += 1
           return (
               len(response_ids) < remaining,
               response_ids,
               response_mask,
               response_logprobs,
               self.tokenizer.decode(response_ids),
           )

       async def generate_tool_response(
           self,
           generate_context,
           trace_prints,
           problem_prompt_ids,
           turn_prompt_ids,
           llm_response_ids,
           llm_response_text,
       ):
           empty_logprobs = [] if self.return_logprobs else None
           _, tool_requests = await self.toolcall_parser(llm_response_text)
           if not tool_requests:
               return False, [], [], empty_logprobs

           tool_responses = await asyncio.gather(*(self.tool_call(req) for req in tool_requests))
           tool_ids = self.get_tool_response_ids(
               [{"role": "tool", "content": resp.text} for resp in tool_responses]
           )
           remaining = self.max_resp_len - (
               len(turn_prompt_ids) + len(llm_response_ids) - len(problem_prompt_ids)
           )
           if len(tool_ids) > remaining:
               return False, [], [], empty_logprobs

           tool_logprobs = [0.0] * len(tool_ids) if self.return_logprobs else None
           return True, tool_ids, [0] * len(tool_ids), tool_logprobs

调用流程
~~~~~~~~

1. **领取批次并按组并发：** 每步训练由 Runner 触发，基类从数据通道取出一个批次，并为每条 query 并发拉起整组轨迹。

2. **初始化轨迹：** 按最大 prompt 长度截断输入，调用 ``pre_process()`` 创建跨轮上下文。

3. **交替执行多轮：** 每轮依次调用 ``generate_llm_response()`` 与 ``generate_tool_response()``，把模型 token（掩码 ``1``）与工具 token（掩码 ``0``）拼接到上下文，直到任一阶段返回 ``False``。

4. **收尾并输出：** 调用 ``post_process()`` 完成收尾，整组汇总后写入输出通道，交给下游 Reward 与 Actor 更新参数。

4. 配置与启动
-------------

在 Hydra YAML 的 ``agentloop`` 下选择注册的解析器（可基于 ``examples/agent/searchr1/config/train_qwen2.5.yaml`` 修改）：

.. code-block:: yaml

   agentloop:
     group_name: "AgentLoopGroup"
     toolcall_parser: "calc"
     max_turns: 3
     print_outputs: False
     is_dynamic_rollout_batch: False

在入口脚本中拉起两个 Worker 组并传入 ``AgentRunner``\ （完整示例见 ``examples/agent/searchr1/train.py``）：

.. code-block:: python

   from rlinf.runners.agent_runner import AgentRunner
   from rlinf.scheduler import NodePlacementStrategy
   from rlinf.workers.agent.tool_worker import ToolWorkerInfo

   agentloop_group = CalcAgentLoopWorker.create_group(
       cfg, component_placement
   ).launch(
       cluster,
       name=cfg.agentloop.group_name,
       placement_strategy=agentloop_placement_strategy,
   )

   tool_workers = {
       CalcToolWorker.create_group().launch(
           cluster,
           name="calc",
           placement_strategy=NodePlacementStrategy([0]),
       ): ToolWorkerInfo(tool_names=["calc"], has_session=False),
   }

   runner = AgentRunner(
       cfg=cfg,
       placement=component_placement,
       train_dataset=train_ds,
       val_dataset=val_ds,
       rollout=rollout_group,
       inference=inference_group,
       actor=actor_group,
       reward=reward_group,
       agent_loop=agentloop_group,
       tool_workers=tool_workers,
   )
   runner.init_workers()
   runner.run()

解析器位于外部仓库时，启动前导出 ``RLINF_EXT_MODULE=my_pkg.rlinf_ext`` 即可在所有 Ray Worker 中自动注册（见 :ref:`out-of-tree-extensions`）。

.. _multi-turn-visual-agents:

多轮视觉 Agent
--------------

编写在多轮交互中接收图像观测的 Agent 时，将第 3 步的 ``AgentLoopWorker`` 替换为 ``MultiAgentLoopWorker`` 并重写 ``run_one_query()``，通过 ``self.create_multimodal_turn_state(prompt_ids)`` 管理多轮文本与图像，使 SGLang rollout 与 Megatron-Bridge 训练保持一致。

在训练配置中启用多模态对齐与 Megatron-Bridge（完整后端参数见 :doc:`../guides/agentic_config` 与 :doc:`mbridge`）：

.. code-block:: yaml

   rollout:
     rollout_backend: sglang
     sglang:
       align_multimodal_inputs: true

   agentloop:
     is_dynamic_rollout_batch: true

   actor:
     training_backend: megatron
     megatron:
       mbridge: true
       use_hf_ckpt: true
       ckpt_convertor:
         hf_model_path: ${rollout.model.model_path}

``model_type`` 设为 ``null`` 时，rollout、actor 和 critic 会从 ``config.json`` 自动识别模型类型；使用 critic 时，请在 ``critic.megatron`` 下配置相同的 Megatron-Bridge 参数。

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 接口
     - 作用
   * - ``self.create_multimodal_turn_state(prompt_ids)``
     - 用首轮初始 token ID 创建单条轨迹的状态对象。
   * - ``state.append_text(text)`` / ``state.append_tokens(ids)``
     - 向当前对话追加用户文本、工具输出或对话模板标记。
   * - ``state.append_image(raw_bytes)``
     - 向当前轮追加一张 PNG 或 JPEG 图像（``bytes``）。
   * - ``state.generate_kwargs()``
     - 获取传给 ``self.generate()`` 的图像参数（尚未出现图像时为空字典）。
   * - ``state.record_turn(result)``
     - 记录本轮生成结果，并推进对话状态用于下一轮调用。

下面的最小实现演示多轮交互循环、图像接入与整条轨迹打分：

.. code-block:: python

   from rlinf.workers.agent.agent_loop import (
       MultiAgentLoopOutput,
       MultiAgentLoopWorker,
   )


   class VisionAgentLoop(MultiAgentLoopWorker):
       async def run_one_query(
           self, prompt_ids: list[int], answer: str
       ) -> MultiAgentLoopOutput:
           max_turns = int(self.cfg.agentloop.get("max_turns", 3))
           max_seq_len = int(self.cfg.runner.seq_length)
           state = self.create_multimodal_turn_state(prompt_ids)
           rows = []
           for turn in range(max_turns):
               remaining = max_seq_len - len(state.prompt_ids)
               if remaining <= 0:
                   break
               result = await self.generate(
                   state.prompt_ids,
                   sampling_params={"max_new_tokens": remaining},
                   **state.generate_kwargs(),
               )
               row = state.record_turn(result)
               rows.append(row)
               if turn + 1 == max_turns:
                   break

               next_text, next_image_bytes = await step_env(row)  # 自定义工具或环境交互
               if next_text is None and next_image_bytes is None:
                   break
               # 按对话模板闭合上一条 assistant 消息（含触及长度上限未输出结束标记的情况）。
               im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
               if not row.response_ids or row.response_ids[-1] != im_end_id:
                   state.append_text("<|im_end|>")
               state.append_text("\n<|im_start|>user\n")
               if next_image_bytes is not None:
                   state.append_image(next_image_bytes)
               if next_text:
                   state.append_text(next_text)
               state.append_text("<|im_end|>\n<|im_start|>assistant\n")

           episode_reward = score_episode(rows, answer)  # 自定义轨迹打分函数
           for row in rows:
               row.reward_score = episode_reward
           if rows:
               rows[-1].is_end = True
           return MultiAgentLoopOutput(single_turn_outputs=rows)

如果第 1 轮调用 ``self.generate()`` 前就需要输入图像，先把图像前的初始文本 token 传给 ``self.create_multimodal_turn_state()``，再依次调用 ``state.append_image()`` 和 ``state.append_text()``，此时 ``len(state.prompt_ids)`` 即为展开后的实际长度。

.. warning::

   Megatron-Bridge 训练会拒绝真实图像区间外出现的 ``<|image_pad|>``、``<|video_pad|>`` 或多余的 ``<|vision_start|>``。追加工具或环境文本前请先过滤这些 token，或在生成时通过 ``sampling_params`` 屏蔽。

.. dropdown:: 快速自检

   启动完整训练前，可用单条命令对本地多模态检查点验证图像对齐链路（支持通过 ``cluster.component_placement.actor`` 指定 1、2 或 8 张 GPU）：

   .. code-block:: bash

      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=<local_vlm_checkpoint>

.. dropdown:: 进阶：底层 generate() 参数与轨迹数据格式

   如果手动管理提示词（不使用 ``self.create_multimodal_turn_state()`` 返回的 ``MultiModalTurnState``），出现图像后的每一轮须满足以下三项要求：

   - 向 ``self.generate()`` 传入下表中的 ``image_data`` 与 ``image_spans`` 参数。
   - 推进 ``prompt_ids`` 时拼接当前轮生成结果，并在新图像位置按与 SGLang 相同的规则展开 ``<|image_pad|>``。
   - 在每轮返回的输出对象中写入如下格式的 ``multi_modal_inputs``：

   .. list-table::
      :header-rows: 1
      :widths: 28 72

      * - 参数 / 字段
        - 要求与格式
      * - ``image_data``
        - 截至当前轮的原始 PNG/JPEG 字节列表，与 ``image_spans`` 一一对应。
      * - ``image_spans``
        - 每张图已展开的 ``<|image_pad|>`` 左闭右开区间 ``[start, end)``，须位于 ``<|vision_start|>`` 与 ``<|vision_end|>`` 之间。
      * - ``multi_modal_inputs["pixel_values"]``
        - 图像特征张量或缓存复用的单图张量列表（出现图像前的纯文本轮次，``multi_modal_inputs`` 为 ``None``）。
      * - ``multi_modal_inputs["image_grid_thw"]``
        - 形状 ``(N, 3)`` 的长整型网格尺寸张量（``N`` 为本轮累计图像数）。
      * - ``multi_modal_inputs["mm_token_type_ids"]``
        - 长度等于 ``prompt_ids + response_ids`` 的 ``uint8`` 张量：真实图像区间为 ``1``，普通文本为 ``0``。Megatron-Bridge 训练会拒绝掩码为 ``0`` 处出现的 ``<|image_pad|>``、``<|video_pad|>`` 或多余的 ``<|vision_start|>``，请在 ``state.append_text()`` 前过滤这些 token，或在 ``self.generate()`` 中通过 ``sampling_params`` 屏蔽。

   包含 ``multi_modal_inputs`` 的批次在训练组批时会自动跳过轨迹打包，避免不同样本的图像混入同一序列。

下一步
------

- **已有 OpenAI API 或外部黑盒 Agent？** 参见 :doc:`黑盒 Agent <openai_agent>`，无需重写解析器与 ``ToolWorker``。
- **扩展到多机异步训练：** 开启 ``runner.async_mode: True``\ （见 :doc:`异步 Agent RL <../guides/async_agentic>`），并按需通过 :doc:`Session Server <../guides/session_server>` 将轨迹存储下沉到 rollout 节点。

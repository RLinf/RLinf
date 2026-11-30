White-Box Agent
===============

A **white-box agent** implements its multi-turn interaction and tool execution directly inside RLinf, giving you full control over prompts, tool parsing, and token loss masks (for example Search-R1 or custom tag-based tool agents). Using a ``<calc>...</calc>`` calculator example, this guide walks through writing a tool parser, ``ToolWorker``, ``AgentLoopWorker``, and wiring them into training.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Component
     - Extension Point
     - Role
   * - Tool parser
     - ``@register_toolcall_parser``
     - Extracts tool names and arguments from model text; returns an empty list to end the trajectory.
   * - ``ToolWorker``
     - Subclass ``ToolWorker``
     - Executes tool requests in an isolated process so I/O or sandboxes never block rollout engines.
   * - ``AgentLoopWorker``
     - Subclass ``AgentLoopWorker``
     - Orchestrates multi-turn generation, tool calls, length limits, and token loss masks.

Overall Call Flow
-----------------

``AgentRunner`` creates all channels and drives the training loop. You only implement the highlighted ``AgentLoopWorker`` and ``ToolWorker``; Rollout and Reward / Actor stay built-in.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/white_box_agent_flow_en.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: AgentRunner full training call flow highlighting AgentLoopWorker and ToolWorker interfaces and channels

   AgentRunner call flow highlighting the custom AgentLoopWorker and ToolWorker interfaces.

1. Parse Tool Calls
-------------------

Register a parser class with ``@register_toolcall_parser("calc")`` and implement async ``__call__(response_text)`` returning ``(plain_text, tool_requests)``. Add it to ``rlinf/agents/tool_call/parsers.py`` (or your external extension package):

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

.. dropdown:: Verify the parser locally on CPU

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

2. Implement ToolWorker
-----------------------

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Method
     - Required
     - Role
   * - ``start_server()``
     - Yes
     - Launch a background async loop that reads requests from the input channel and writes replies to the output channel under the same session ID.
   * - ``stop_server()``
     - Yes
     - Cancel the background task and clean up external connections or sandboxes at shutdown.
   * - ``init_worker()``
     - Optional
     - The base class already saves both channels; override only if you open extra clients.

Catch execution errors into a failed response so malformed model output never crashes training. If your tool holds per-trajectory state (``has_session=True``), also handle session start and end requests.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Implement the calculator tool (for example in ``rlinf/agents/calc/calc_tool_worker.py``):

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

Call Flow
~~~~~~~~~

1. **Channel wiring:** Before training, the runner creates a dedicated input channel per tool group and one shared output channel, passing both via ``init_worker()``.

2. **Startup:** Right before the step loop, the runner calls ``start_server()`` to launch the background consumer.

3. **Request & reply:** During rollout, the agent loop pushes requests onto the input channel; ``ToolWorker`` evaluates them and writes replies to the output channel with the matching ``session_id`` so the caller wakes up.

4. **Shutdown:** When training finishes, the runner calls ``stop_server()`` to cancel the loop cleanly.

For HTTP and stateful-session examples, see ``rlinf/agents/searchr1/search_tool_worker.py`` and ``rlinf/agents/rstar2/rstar2_agent_loop.py``.

3. Implement AgentLoopWorker
----------------------------

.. note::

   For dynamic batches (``is_dynamic_rollout_batch: True``) or async training, subclass ``MultiAgentLoopWorker`` instead (see ``rlinf/agents/searchr1/searchr1_agent_loop.py``).

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 12 60

   * - Method
     - Required
     - Role
   * - ``generate_llm_response()``
     - Yes
     - Call ``self.generate()`` for one model turn and set model token masks to ``1``.
   * - ``generate_tool_response()``
     - Yes
     - Parse tool tags, call ``self.tool_call()``, encode tool text, and set tool token masks to ``0``; return ``False`` when there are no tool calls.
   * - ``pre_process()``
     - Optional
     - Initialize per-trajectory state shared across turns (such as turn counters or session IDs).
   * - ``post_process()``
     - Optional
     - Finalize a completed trajectory (such as releasing sessions or attaching extra fields).

Inside these methods, reuse three built-in helpers: ``self.generate()`` (model generation), ``self.tool_call()`` (tool dispatch), and ``self.get_tool_response_ids()`` (chat-template encoding of tool replies).

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Implement the calculator loop (for example in ``rlinf/agents/calc/calc_agent_loop.py``):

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

Call Flow
~~~~~~~~~

1. **Batch dispatch:** On each step, the runner triggers rollout; the base worker pops a query batch from the input channel and spawns concurrent trajectory tasks per group.

2. **Per-query init:** Each trajectory truncates its prompt to the configured limit and initializes state via ``pre_process()``.

3. **Turn loop:** Each turn runs ``generate_llm_response()`` then ``generate_tool_response()``, appending LLM tokens (mask ``1``) and tool tokens (mask ``0``) until either hook returns ``False``.

4. **Hand-off:** After ``post_process()``, the completed group is packed and written to the output channel for Reward and Actor workers.

4. Configure and Launch
-----------------------

Select your registered parser under ``agentloop`` in YAML (starting from ``examples/agent/searchr1/config/train_qwen2.5.yaml``):

.. code-block:: yaml

   agentloop:
     group_name: "AgentLoopGroup"
     toolcall_parser: "calc"
     max_turns: 3
     print_outputs: False
     is_dynamic_rollout_batch: False

Launch both worker groups in your entry script and pass them to ``AgentRunner`` (see ``examples/agent/searchr1/train.py`` for the full script):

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

If the parser lives outside RLinf, export ``RLINF_EXT_MODULE=my_pkg.rlinf_ext`` before launching so every Ray worker registers it automatically (see :ref:`out-of-tree-extensions`).

.. _multi-turn-visual-agents:

Multi-Turn Visual Agents
------------------------

For multi-turn agents that receive image observations, subclass ``MultiAgentLoopWorker`` instead of ``AgentLoopWorker`` in Step 3 and implement ``run_one_query()``. Use ``self.create_multimodal_turn_state(prompt_ids)`` to track text and images across turns so SGLang rollout and Megatron-Bridge training stay aligned.

Enable multimodal alignment and Megatron-Bridge in your training YAML (see :doc:`../guides/agentic_config` and :doc:`mbridge` for backend options):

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

When ``model_type`` is ``null``, rollout, actor, and critic auto-detect it from ``config.json``; if you enable a critic, mirror the same Megatron-Bridge settings under ``critic.megatron``.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - API
     - Role
   * - ``self.create_multimodal_turn_state(prompt_ids)``
     - Start tracking a new trajectory from the initial prompt token IDs.
   * - ``state.append_text(text)`` / ``state.append_tokens(ids)``
     - Add user text, tool output, or chat-template markers to the conversation.
   * - ``state.append_image(raw_bytes)``
     - Add a PNG or JPEG image (``bytes``) to the current turn.
   * - ``state.generate_kwargs()``
     - Get the image kwargs to pass into ``self.generate()`` (empty before any image arrives).
   * - ``state.record_turn(result)``
     - Record the model reply for this turn and advance the conversation state for the next turn.

The minimal loop below shows multi-turn generation, image turns, and episode scoring:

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

               next_text, next_image_bytes = await step_env(row)  # your tool or environment step
               if next_text is None and next_image_bytes is None:
                   break
               # Close the previous assistant message per chat template, including length-capped turns.
               im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
               if not row.response_ids or row.response_ids[-1] != im_end_id:
                   state.append_text("<|im_end|>")
               state.append_text("\n<|im_start|>user\n")
               if next_image_bytes is not None:
                   state.append_image(next_image_bytes)
               if next_text:
                   state.append_text(next_text)
               state.append_text("<|im_end|>\n<|im_start|>assistant\n")

           episode_reward = score_episode(rows, answer)  # your episode scorer
           for row in rows:
               row.reward_score = episode_reward
           if rows:
               rows[-1].is_end = True
           return MultiAgentLoopOutput(single_turn_outputs=rows)

When turn 1 already includes an image before the first ``self.generate()`` call, pass the initial text tokens before the image to ``self.create_multimodal_turn_state()`` and call ``state.append_image()`` / ``state.append_text()`` upfront so ``len(state.prompt_ids)`` reflects the full prompt length.

.. warning::

   Megatron-Bridge training rejects ``<|image_pad|>``, ``<|video_pad|>``, or stray ``<|vision_start|>`` tokens outside real images. Strip them from tool or environment text before appending to the prompt, or suppress them via ``sampling_params`` during generation.

.. dropdown:: Quick Self-Check

   Run the single-command alignment check against a local VLM checkpoint before launching a full RL run (supports 1, 2, or 8 GPUs via ``cluster.component_placement.actor``):

   .. code-block:: bash

      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=<local_vlm_checkpoint>

.. dropdown:: Advanced: Low-Level generate() Arguments and Trajectory Data Format

   If you manage prompts manually instead of using ``MultiModalTurnState`` returned by ``self.create_multimodal_turn_state()``, keep three contracts aligned on every turn after an image appears:

   - Pass the cumulative ``image_data`` and ``image_spans`` arguments below to ``self.generate()``.
   - Append each sampled response and expand new images with the same ``<|image_pad|>`` counts as SGLang when advancing ``prompt_ids``.
   - Populate ``multi_modal_inputs`` on each returned turn output as summarized below:

   .. list-table::
      :header-rows: 1
      :widths: 28 72

      * - Argument / Field
        - Contract & Shape
      * - ``image_data``
        - Cumulative list of raw PNG or JPEG bytes, 1-to-1 with ``image_spans``.
      * - ``image_spans``
        - Half-open ``[start, end)`` ranges of expanded image pad tokens between ``<|vision_start|>`` and ``<|vision_end|>``.
      * - ``multi_modal_inputs["pixel_values"]``
        - Concatenated tensor or cache-shared list of per-image tensors (``multi_modal_inputs`` is ``None`` on text-only turns before any image).
      * - ``multi_modal_inputs["image_grid_thw"]``
        - Long tensor of shape ``(N, 3)`` for all ``N`` cumulative images in the turn.
      * - ``multi_modal_inputs["mm_token_type_ids"]``
        - ``uint8`` tensor matching ``prompt_ids + response_ids`` length: ``1`` inside real image spans, ``0`` for text. Megatron-Bridge training rejects ``<|image_pad|>``, ``<|video_pad|>``, or stray ``<|vision_start|>`` tokens where this mask is ``0``, so strip them before ``state.append_text()`` or suppress them via ``sampling_params`` in ``self.generate()``.

   Training collation automatically skips trajectory packing on batches with ``multi_modal_inputs`` so distinct images never fold together.

Next Steps
----------

- **Already have an OpenAI API or external agent?** Follow :doc:`Black-Box Agent <openai_agent>` to connect without rewriting parsers or ``ToolWorker``.
- **Scale asynchronously across nodes:** Enable ``runner.async_mode: True`` (:doc:`Async Agentic RL <../guides/async_agentic>`) and offload rollout payloads with :doc:`Session Server <../guides/session_server>`.

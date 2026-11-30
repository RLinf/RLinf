Qwen3.5 多轮视觉 Agent 训练
===========================

用于训练跨多轮接收图像的 Qwen3.5 与 Qwen3.8 视觉 Agent。开启多轮图像对齐后，SGLang rollout 与 Megatron-Bridge 训练会使用相同的预处理图像和图像位置。

准备工作
--------

配置训练前，先确认硬件、模型与软件环境满足以下要求。

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 项目
     - 说明
   * - **支持组合**
     - 本地稠密 Qwen3.5 / Qwen3.8 模型，搭配默认 SGLang rollout 与 Megatron-Bridge 训练（支持流水线并行 PP 与上下文并行 CP）。
   * - **暂不支持**
     - 视频或音频输入、FSDP 训练、``session_server.enable: true``，以及独立部署的 ``inference`` / ``actor_inference`` / ``critic_inference`` 节点。
   * - **硬件要求**
     - Megatron-Bridge Actor 与 Critic 训练建议使用多张 80 GB+ 显存 GPU（运行完整验证脚本需要 2 张或 8 张 80 GB 显存 GPU；仅做单卡 rollout 验证时，1 张 24 GB+ 显存 GPU 即可）。
   * - **运行环境**
     - Python 3.12 ``agentic`` 环境，包含 SGLang ``0.5.12.post1`` 或更高版本（对应 :doc:`version` 中的默认 SGLang 版本）、Megatron Core 0.18.x、Megatron-Bridge 0.5.0（见 :doc:`../extending/mbridge`）与 ``fla-core``\ （随 ``requirements/install.sh agentic`` 一并安装）。

.. dropdown:: 安装 agentic 环境

   在仓库根目录执行以下命令创建 Python 3.12 ``agentic`` 环境（镜像源与安装参数见 :doc:`../start/installation`；Megatron-Bridge 依赖 Python 3.12，不能直接使用 Python 3.11 的 reasoning 镜像）：

   .. code-block:: bash

      bash requirements/install.sh agentic && source .venv/bin/activate

第 1 步：验证环境与模型
-----------------------

下载 ``Qwen/Qwen3.5-4B`` 并运行内置验证脚本（默认使用 2 张 GPU），在正式训练前确认环境和模型链路正常：

.. code-block:: bash

   hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B
   bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B

日志中两轮 rollout 均输出 ``passed``，且最终打印的 Actor 与 Critic JSON 中 ``loss`` 为有限值、``grad_norm`` 与 ``changed`` 参数数均大于 0，说明验证通过。

.. dropdown:: 查看 2×A100 80 GB 预期输出

   .. code-block:: json

      {"role": "actor", "ranks": [{"rank": 0, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 294976}, {"rank": 1, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 272955}]}
      {"role": "critic", "ranks": [{"rank": 0, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}, {"rank": 1, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}]}

.. dropdown:: 单卡与 8 卡运行方式

   可用 ``cluster.component_placement.actor`` 指定参与验证的 GPU（默认使用 2 张卡，可见 1 张或 8 张卡时自动使用全部可见卡）：

   - **单卡**\ （仅验证 rollout）：跳过两卡张量并行的 Megatron 更新，仅检查两轮图像对齐（日志输出 ``Turn 2 passed`` 即通过）。
   - **8 卡**\ （``0-7``）：运行包含 Actor 与 Critic 参数更新的完整验证（``TP=2, DP=4``）。

   .. code-block:: bash

      # 单卡仅测 SGLang 两轮图像对齐
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0

      # 8 卡（TP=2、DP=4）完整验证
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0-7

第 2 步：配置训练
-----------------

多轮图像对齐默认关闭。在训练 YAML 中开启 ``rollout.sglang.align_multimodal_inputs: true``，并配套启用动态 batch 与 Megatron-Bridge：

.. code-block:: yaml

   agentloop:
     is_dynamic_rollout_batch: true
   rollout:
     model:
       model_path: ./Qwen3.5-4B
     sglang:
       align_multimodal_inputs: true
   actor:
     training_backend: megatron
     megatron:
       mbridge: true
       use_hf_ckpt: true
       ckpt_convertor:
         hf_model_path: ${rollout.model.model_path}

Qwen3.5 和 Qwen3.8 的 ``model_type`` 会从权重目录的 ``config.json`` 自动识别，无需在 ``rollout``、``actor`` 或 ``critic`` 中手动填写。

.. dropdown:: 可选：同时训练 Critic

   开启 ``critic.use_critic_model: true`` 时，``critic`` 同样需要启用 Megatron-Bridge：

   .. code-block:: yaml

      critic:
        use_critic_model: true
        training_backend: megatron
        megatron:
          mbridge: true
          use_hf_ckpt: true
          ckpt_convertor:
            hf_model_path: ${rollout.model.model_path}

.. dropdown:: 可选：复用 rollout 的 logprob

   默认在训练侧重算 logprob（``algorithm.recompute_logprobs: true``）。如需直接复用 SGLang 返回的 logprob，改为以下配置：

   .. code-block:: yaml

      algorithm:
        recompute_logprobs: false
      rollout:
        return_logprobs: true

.. note::

   多轮图像对齐保证 SGLang 与 Megatron-Bridge 使用相同的预处理图像和图像位置；推理和训练两套后端之间的浮点与算子实现差异，仍可能带来细微的 logprob 数值偏差。

第 3 步：接入视觉 Agent
-----------------------

按照 :ref:`multi-turn-visual-agents` 编写多轮视觉交互循环，在每轮中追加图像、透传图像参数并为整条轨迹打分。

.. warning::

   Megatron-Bridge 训练会拒绝真实图像区间外出现的视觉特殊 token（``<|image_pad|>``、``<|video_pad|>`` 或多余的 ``<|vision_start|>``）。编写 Agent（:ref:`multi-turn-visual-agents`）时，请过滤环境文本中的这些 token，或在每次生成的 SGLang ``sampling_params`` 中将其屏蔽。

常见问题排查
------------

遇到配置或环境异常时，按以下说明排查：

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 报错关键词
     - 处理方式
   * - ``non-empty image_spans and matching image_data``
     - 仅在传入图像时提供图像区间，并确保区间数量与图像列表一致；推荐使用 :ref:`multi-turn-visual-agents` 中的辅助接口。
   * - ``SGLang image patch width ... differs``
     - 确认 Agent 使用与 ``rollout.model.model_path`` 相同的模型路径，且未单独修改与 SGLang 不一致的图像尺寸配置。
   * - ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` 冲突
     - 清除自定义的 ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` 环境变量（执行 ``unset``），由 RLinf 在启动 SGLang 时自动注册处理器。
   * - ``Found literal visual special token(s) outside real image spans``
     - 编写 Agent（:ref:`multi-turn-visual-agents`）时，在拼接环境文本前过滤 ``<|image_pad|>``、``<|video_pad|>`` 与多余的 ``<|vision_start|>``，或在每次生成的 SGLang ``sampling_params`` 中屏蔽这些 token。

相关指南
--------

- :doc:`../extending/new_agent`：编写自定义多轮视觉 Agent（见 :ref:`multi-turn-visual-agents`）。
- :doc:`../extending/mbridge`：Megatron-Bridge 依赖安装、checkpoint 加载与常见问题。
- :doc:`5D`：Megatron 张量并行、流水线并行与上下文并行配置说明。
- :doc:`agentic_config`：Agentic 训练 YAML 配置参考。
- :doc:`version`：SGLang 与 vLLM 版本兼容表。

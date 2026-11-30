Qwen3.5 多轮视觉 Agent 训练
===========================

训练多轮 Qwen3.5 或 Qwen3.8 视觉 Agent 时，开启多轮图像对齐即可让 SGLang rollout 与 Megatron-Bridge 训练使用相同的预处理图像和图像区间。

适用范围与环境
--------------

确认硬件、模型与软件环境满足以下要求后再配置训练。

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

配置训练
--------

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

Qwen3.5 和 Qwen3.8 的 ``model_type`` 会从权重目录的 ``config.json`` 自动识别，无需在 ``rollout``、``actor`` 或 ``critic`` 中手动填写。开发配套的多轮视觉 Agent 时，按照 :ref:`multi-turn-visual-agents` 完成多轮交互与图像区间记录。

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

快速验证
--------

下载 ``Qwen/Qwen3.5-4B`` 后，运行内置验证脚本（默认使用 2 张 GPU），用合成图像检查两轮图像对齐以及 Actor 和 Critic 的单步参数更新（不读取上方的自定义训练 YAML）：

.. code-block:: bash

   hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B
   bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B

日志中两轮 rollout 均输出 ``passed``，且最终打印的 Actor 与 Critic JSON 中 ``loss`` 为有限值、``grad_norm`` 与 ``changed`` 参数数均大于 0，说明多轮图像对齐运行正常。

.. dropdown:: 查看 2×A100 80 GB 预期输出

   .. code-block:: json

      {"role": "actor", "ranks": [{"rank": 0, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 294976}, {"rank": 1, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 272955}]}
      {"role": "critic", "ranks": [{"rank": 0, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}, {"rank": 1, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}]}

.. dropdown:: 单卡 rollout 与 8 卡验证

   可用 ``cluster.component_placement.actor`` 指定参与验证的 GPU（默认使用 2 张卡，可见 1 张或 8 张卡时自动使用全部可见卡）：

   - **单卡**\ （仅验证 rollout）：跳过两卡张量并行的 Megatron 更新，仅检查两轮图像对齐（日志输出 ``Turn 2 passed`` 即通过）。
   - **8 卡**\ （``0-7``）：运行包含 Actor 与 Critic 参数更新的完整验证（``TP=2, DP=4``）。

   .. code-block:: bash

      # 单卡仅测 SGLang 两轮图像对齐
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0

      # 8 卡（TP=2、DP=4）完整验证
      bash examples/agent/qwen35/run_image_alignment.sh rollout.model.model_path=./Qwen3.5-4B cluster.component_placement.actor=0-7

常见报错与排查
--------------

配置不匹配或环境变量冲突时，按以下对应方式处理：

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 报错关键词
     - 处理方式
   * - ``non-empty image_spans and matching image_data``
     - 仅在传入图像时提供图像区间，并确保区间数量与图像列表一致；推荐使用 :ref:`multi-turn-visual-agents` 中的多轮状态辅助接口。
   * - ``SGLang image patch width ... differs``
     - 确认 Agent 使用与 ``rollout.model.model_path`` 相同的模型路径，且未单独修改与 SGLang 不一致的图像尺寸配置。
   * - ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` 冲突
     - 清除自定义的 ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` 环境变量（执行 ``unset``），由 RLinf 在启动 SGLang 时自动注册处理器。
   * - ``Found literal visual special token(s) outside real image spans``
     - Megatron-Bridge 训练会拒绝真实图像区间外出现的 ``<|image_pad|>``、``<|video_pad|>`` 或多余的 ``<|vision_start|>``。编写 Agent 时请在拼接环境文本前过滤这些 token，或在每次生成传入的 SGLang ``sampling_params`` 中将其屏蔽（见 :ref:`multi-turn-visual-agents`）。

工作原理
--------

多轮图像对齐分三步协调 Agent、rollout 与 Megatron-Bridge 训练：

1. **Agent 预展开图像占位 token**：生成前用与 SGLang 相同的图像处理器展开当前图像的 ``<|image_pad|>``，并记录图像区间。
2. **SGLang 按区间编码**：SGLang 只对已标记的图像区间编码真实图像，避免文本中意外出现的 ``<|image_pad|>`` 或 ``<|vision_start|>`` 影响 rollout。
3. **Megatron-Bridge 校验与训练**：训练前先检查记录的图像区间外没有 ``<|image_pad|>``、``<|video_pad|>`` 或多余的 ``<|vision_start|>``，再使用对齐后的图像张量和图像区间训练模型。

.. note::

   多轮图像对齐保证 SGLang 与 Megatron-Bridge 使用相同的预处理图像和图像区间；推理和训练两套后端之间的浮点与算子实现差异，仍可能带来细微的 logprob 数值偏差。

相关指南
--------

- :doc:`../extending/new_agent`：编写自定义多轮视觉 Agent（见 :ref:`multi-turn-visual-agents`）。
- :doc:`../extending/mbridge`：Megatron-Bridge 依赖安装、checkpoint 加载与常见问题。
- :doc:`5D`：Megatron 张量并行、流水线并行与上下文并行配置说明。
- :doc:`agentic_config`：Agentic 训练 YAML 配置参考。
- :doc:`version`：SGLang 与 vLLM 版本兼容表。

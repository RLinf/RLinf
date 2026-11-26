Qwen3.5 多轮视觉 Agent 训练
===========================

在需要跨多轮接收图像输入的 Qwen3.5 视觉 Agent 训练中开启多轮图像对齐。该功能保证 SGLang rollout 与 Megatron-Bridge 训练使用相同的预处理图像和图像区间，避免模型以普通文本输出的图像占位 token 污染历史视觉上下文。

适用范围与环境
--------------

确认硬件、模型与软件环境满足以下要求后再配置训练。

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 项目
     - 说明
   * - **支持组合**
     - 本地稠密 Qwen3.5 模型，搭配默认 SGLang rollout 与 Megatron-Bridge 训练（支持流水线并行 PP 与上下文并行 CP）。
   * - **暂不支持**
     - 视频或音频输入、FSDP 训练、``session_server.enable: true``，以及独立部署的 ``inference`` / ``actor_inference`` / ``critic_inference`` 节点。
   * - **硬件要求**
     - 单卡 rollout 验证至少需要 1 张 24 GB+ 显存的 GPU；运行包含 Actor 与 Critic 参数更新的完整验证需要 2 张或 8 张 80 GB 显存 GPU。
   * - **运行环境**
     - Python 3.12 ``agentic`` 环境，包含 SGLang ``0.5.12.post1`` 或更高版本（对应 :doc:`version` 中的默认 SGLang 版本）、Megatron Core 0.18.x、Megatron-Bridge 0.5.0（见 :doc:`../extending/mbridge`）与 ``fla-core``\ （随 ``requirements/install.sh agentic`` 一并安装）。

.. dropdown:: 安装 agentic 环境

   在仓库根目录执行以下命令创建 Python 3.12 ``agentic`` 环境（镜像源与安装参数见 :doc:`../start/installation`；Megatron-Bridge 依赖 Python 3.12，不能直接使用 Python 3.11 的 reasoning 镜像）：

   .. code-block:: bash

      bash requirements/install.sh agentic --sglang 0.5.12.post1 && source .venv/bin/activate

配置训练
--------

多轮图像对齐默认关闭。在训练 YAML 中开启 ``rollout.sglang.align_multimodal_inputs: true``，并配套启用动态 batch 与 Megatron-Bridge：

.. code-block:: yaml

   agentloop:
     is_dynamic_rollout_batch: true
   session_server:
     enable: false
   rollout:
     model:
       model_type: qwen3_5
       model_path: ./Qwen3.5-4B
     sglang:
       align_multimodal_inputs: true
   actor:
     training_backend: megatron
     model:
       model_type: qwen3_5
     megatron:
       mbridge: true
       use_hf_ckpt: true
       ckpt_convertor:
         hf_model_path: ${rollout.model.model_path}

开发配套的多轮视觉 Agent 时，按照 :ref:`multi-turn-visual-agents` 完成多轮交互与图像区间记录。

.. dropdown:: 可选：同时训练 Critic

   开启 ``critic.use_critic_model: true`` 时，``critic`` 同样需要启用 Megatron-Bridge：

   .. code-block:: yaml

      critic:
        use_critic_model: true
        training_backend: megatron
        model:
          model_type: qwen3_5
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

日志中两轮 rollout 均输出 ``passed``，且最终打印的 Actor 与 Critic JSON 中 ``loss`` 为有限值、``grad_norm`` 与 ``changed`` 参数数均大于 0，说明对齐链路正常。

.. dropdown:: 查看 2×A100 80 GB 预期输出

   .. code-block:: json

      {"role": "actor", "ranks": [{"rank": 0, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 294976}, {"rank": 1, "loss": -0.960578441619873, "grad_norm": 290.3426818847656, "changed": 272955}]}
      {"role": "critic", "ranks": [{"rank": 0, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}, {"rank": 1, "loss": 0.5, "grad_norm": 1544.2181396484375, "changed": 49}]}

.. dropdown:: 单卡 rollout 与 8 卡验证

   可用 ``cluster.component_placement.actor`` 指定参与验证的 GPU。不指定时，整机 GPU 均可见则默认使用 ``0-1``；若作业环境限制了可见 GPU，可见 1、2 或 8 张卡时自动使用全部可见卡（支持非连续卡号），可见 3–7 张卡时取前 2 张：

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
     - 仅在传入图像时附带对应区间且数量与图像列表一致；推荐改用 :ref:`multi-turn-visual-agents` 中的多轮状态辅助接口。
   * - ``SGLang image patch width ... differs``
     - 确认 Agent 使用与 ``rollout.model.model_path`` 相同的模型路径，且未单独修改与 SGLang 不一致的图像尺寸配置。
   * - ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` 冲突
     - 清除自定义的 ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` 环境变量（执行 ``unset``），由 RLinf 在启动 SGLang 时自动注册处理器。

工作原理
--------

多轮图像对齐分三步打通 Agent、rollout 与 Megatron-Bridge 训练：

1. **Agent 预展开图像占位 token**：生成前用与 SGLang 相同的图像处理器展开当前图像的 ``<|image_pad|>``，并记录图像区间。
2. **SGLang 按区间编码**：SGLang 只对图像区间内的占位 token 编码真实图像，把生成文本中以普通文本输出的图像占位 token 当作普通文本。
3. **Megatron-Bridge 按掩码前向**：训练前向保留完整文本序列与原有 PP、CP 排布，仅在视觉特征写入和 M-RoPE 索引阶段屏蔽生成文本中的图像占位 token。

.. dropdown:: 跨后端 logprob 数值差异说明

   对齐链路保证 SGLang 与 Megatron-Bridge 使用相同的预处理图像和图像区间；推理和训练两套后端之间的浮点与算子实现差异，仍可能带来细微的 logprob 数值偏差。

相关指南
--------

- :doc:`../extending/new_agent`：编写自定义多轮视觉 Agent（见 :ref:`multi-turn-visual-agents`）。
- :doc:`../extending/mbridge`：Megatron-Bridge 依赖安装、checkpoint 加载与常见问题。
- :doc:`5D`：Megatron 张量并行、流水线并行与上下文并行配置说明。
- :doc:`agentic_config`：Agentic 训练 YAML 配置参考。
- :doc:`version`：SGLang 与 vLLM 版本兼容表。

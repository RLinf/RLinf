Agent 配置
==========

本节介绍智能体和推理 RL 训练专用的配置参数（数学推理、代码智能体、多智能体系统）。
这些参数扩展了 :doc:`basic_config` 中的共享配置。

runner
---------------

推理和多轮 Agent 训练中序列长度差异很大，固定微批容易浪费显存或触发 OOM。开启 ``runner.enable_dynamic_batch_size: True`` 并按显存上限设置 ``runner.max_tokens_per_mbs``，Megatron 和 FSDP 就会动态打包变长序列，同时不改变内置 Loss 目标和监控指标的计算结果。

.. code:: yaml

  runner:
    enable_dynamic_batch_size: False
    max_tokens_per_mbs: 2048

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``runner.enable_dynamic_batch_size``
     - 开启按序列长度动态打包微批（支持 Megatron actor/critic 与 FSDP actor）。
   * - ``runner.max_tokens_per_mbs``
     - 开启动态批后，单个微批允许打包的最大 token 数。

.. dropdown:: Loss 权重选择与配置约束

   动态批只是显存和吞吐优化，开启与否不会改变 4 种内置 ``algorithm.loss_agg_func`` 的训练目标：

   - **单轮训练与 critic**：``token-mean`` 按整个 minibatch 的有效 token 等权平均，``seq-mean-*`` 按每条序列等权平均。需要按序列等权的标准 GRPO 权重时，设置 ``algorithm.loss_agg_func: "seq-mean-token-mean"``。
   - **多智能体训练**：配置了非空 ``algorithm.loss_scales``，或未启用 critic 且开启 ``actor.pack_traj`` 拼接多轮轨迹时，开启动态批后仍会保持原有的按序列与按轮次权重不变。
   - **轨迹拼接下使用均匀 token 权重**：开启 ``actor.pack_traj: True`` 后，如果希望所有动作 token 等权，把 ``algorithm.loss_scales`` 置空并设置 ``algorithm.use_valid_token_scale: True`` 即可。
   - **不支持的配置组合**：开启 ``algorithm.use_valid_token_scale: True`` 需配合 ``token-mean``、非具身 ``runner.task_type`` 以及空 ``algorithm.loss_scales``；启用 ``critic.use_critic_model`` 同样不支持非空 loss scales。

algorithm
---------------

.. code:: yaml

  algorithm:
    n_minibatches: 4
    training_batch_size_per_gpu: 1
    rollout_batch_size_per_gpu: null

    recompute_logprobs: True
    shuffle_rollout: False

    clip_ratio_low: null
    clip_ratio_high: null
    grpo_std_floor: null

    sampling_params:
      max_new_tokens: ${subtract:${runner.seq_length}, ${data.max_prompt_length}}
      min_new_tokens: 1

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``algorithm.n_minibatches``
     - 每个批次的梯度更新次数。
   * - ``algorithm.training_batch_size_per_gpu``
     - 每个 Actor GPU 的微批大小。
   * - ``algorithm.rollout_batch_size_per_gpu``
     - 每个 GPU 的推理微批；``null`` 表示将全局 rollout 批均匀分配到各推理实例。
   * - ``algorithm.recompute_logprobs``
     - 在训练引擎中重新计算对数概率，而非信任 rollout 引擎的取值。
   * - ``algorithm.shuffle_rollout``
     - 在优化步之前对 rollout 样本进行打乱。
   * - ``algorithm.clip_ratio_low`` / ``clip_ratio_high``
     - 非对称 PPO 裁剪界；``null`` 时回退到 ``ratio_clip_eps``\ （见 :doc:`basic_config`）。
   * - ``algorithm.grpo_std_floor``
     - 可选非负浮点数（默认 ``null``）。在 GRPO 优势归一化除法前为组内奖励标准差设置下界，避免组内奖励近乎坍缩时放大噪声优势。配置加载时校验其必须为有限值且 ``>= 0``。
   * - ``algorithm.sampling_params.max_new_tokens``
     - 最大生成 token 数；由 ``runner.seq_length`` 与 ``data.max_prompt_length`` 计算得到。
   * - ``algorithm.sampling_params.min_new_tokens``
     - 最小生成 token 数。

共享的损失/优势相关键（``loss_type``、``adv_type``、``kl_beta``、
``ratio_clip_eps``、``group_size``、``sampling_params.temperature`` 等）在
:doc:`basic_config` 中说明。

rollout
---------------

.. code:: yaml

  rollout:
    rollout_backend: sglang       # [sglang, vllm]

    enforce_eager: False
    distributed_executor_backend: mp   # ray 或 mp
    disable_log_stats: False
    detokenize: False
    padding: null                 # 为 null 时使用 tokenizer.pad_token_id
    eos: null                     # 为 null 时使用 tokenizer.eos_token_id

    tensor_parallel_size: 1
    pipeline_parallel_size: 1

    return_logprobs: ${not:${algorithm.recompute_logprobs}}

    validate_weight: False
    validate_save_dir: null
    print_outputs: False

    max_running_requests: 64
    cuda_graph_max_bs: 128
    sync_fp32_modules: null       # 仅 SGLang + FSDP actor 支持；例如 ["visual", "A_log"]

    sglang:
      backend_type: server        # [server, engine]
      attention_backend: triton   # [flashinfer, triton]
      decode_log_interval: 500000
      use_torch_compile: False
      torch_compile_max_bs: 128

    vllm:
      attention_backend: FLASH_ATTN  # [FLASH_ATTN, XFORMERS]
      enable_chunked_prefill: True
      enable_prefix_caching: True
      enable_flash_infer_sampler: True
      max_num_batched_tokens: null

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``rollout.rollout_backend``
     - 使用的生成后端（``sglang`` 或 ``vllm``）。决定 ``sglang`` / ``vllm`` 哪个子块生效。
   * - ``rollout.enforce_eager``
     - 为 True 时禁用 CUDA 图捕获以缩短预热时间。
   * - ``rollout.distributed_executor_backend``
     - 启动 rollout Worker 的后端（``mp`` 或 ``ray``）。
   * - ``rollout.disable_log_stats``
     - 抑制后端的周期性统计日志。
   * - ``rollout.detokenize``
     - 为调试反 token 化输出（RL 通常仅使用 token id）。
   * - ``rollout.padding``
     - pad token id 覆盖；``null`` 时使用 ``tokenizer.pad_token_id``。
   * - ``rollout.eos``
     - EOS token id 覆盖；``null`` 时使用 ``tokenizer.eos_token_id``。
   * - ``rollout.tensor_parallel_size``
     - 生成后端内部的 TP 并行度。见 :doc:`5D`。
   * - ``rollout.pipeline_parallel_size``
     - 生成后端内部的 PP 并行度。见 :doc:`5D`。
   * - ``rollout.return_logprobs``
     - 引擎是否返回对数概率；默认为 ``algorithm.recompute_logprobs`` 的取反。
   * - ``rollout.validate_weight``
     - 首次发送全部权重以进行交叉校验/验证。
   * - ``rollout.validate_save_dir``
     - 启用验证时用于保存对比权重的目录。
   * - ``rollout.print_outputs``
     - 打印引擎的 token id/文本以供调试。
   * - ``rollout.max_running_requests``
     - 最大并发解码请求数。
   * - ``rollout.cuda_graph_max_bs``
     - 可使用 CUDA 图的最大批大小。
   * - ``rollout.sync_fp32_modules``
     - 可选的点分隔参数/模块路径组件列表（默认 ``null``），用于在 FSDP actor 向 SGLang rollout 同步权重时保持匹配张量为 FP32（例如 ``["visual", "A_log"]`` 用于保护 VLM 视觉编码器和 Mamba/GDN 的 ``A_log`` 衰减参数）。与按 ``nn.Module`` 路径匹配的 ``actor.fsdp_config.mixed_precision.fp32_modules`` 不同，此选项按完整 HF 参数名匹配（因此支持 ``A_log`` 等叶子参数）。仅支持 ``rollout.rollout_backend: sglang`` 且 ``actor.training_backend: fsdp``。

**SGLang 后端（``rollout.sglang``）：**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``rollout.sglang.backend_type``
     - 以独立 HTTP 子进程（``server``，推荐）或进程内引擎（``engine``，兼容存量同步配置的默认值）启动 SGLang。异步训练、 :doc:`session_server` 与 ``rollout.sglang.env`` 均要求设为 ``server``。
   * - ``rollout.sglang.attention_backend``
     - 注意力内核后端（``flashinfer`` 或 ``triton``）。
   * - ``rollout.sglang.decode_log_interval``
     - SGLang 记录解码统计的间隔（步）。
   * - ``rollout.sglang.use_torch_compile``
     - 在 SGLang 内启用 ``torch.compile``。
   * - ``rollout.sglang.torch_compile_max_bs``
     - 可使用 ``torch.compile`` 的最大批大小。
   * - ``rollout.sglang.env``
     - 注入到 ``server`` 子进程的环境变量，键值须为字符串（YAML 中的数字加引号，如 ``"1"``）。启用 :doc:`session_server` 时，改用 ``session_server.engine_keep_alive_s``，不要设置 ``SGLANG_TIMEOUT_KEEP_ALIVE``。
   * - ``rollout.sglang.<option>``
     - 其余 SGLang 原生选项，在 ``engine`` 与 ``server`` 模式下均直接透传，并在 rollout worker 初始化时按已安装的 SGLang 版本校验。

``rollout.sglang`` 调优示例：

.. code:: yaml

  rollout:
    sglang:
      backend_type: server
      attention_backend: flashinfer
      # 投机解码（仅适用于含 NEXTN / MTP draft 头的权重）
      # speculative_algorithm: NEXTN
      # speculative_eagle_topk: 1
      # speculative_num_steps: 3
      # speculative_num_draft_tokens: 4
      # speculative_attention_mode: decode
      # 混合 Mamba 缓存调优（仅适用于混合 Mamba 模型）
      # max_mamba_cache_size: 160
      # mamba_scheduler_strategy: extra_buffer   # SGLang 0.5.22+ 使用 mamba_radix_cache_strategy
      # 子进程环境变量（仅 backend_type: server 支持）
      # env:
      #   SGLANG_MM_PRECOMPUTE_HASH: "1"

不要在此块中设置运行时分配或由 RLinf 管理的字段（如 ``host``、``port``、``pp_size``、``load_format``），也不要重复配置已在 ``rollout`` 顶层管理的选项（如 TP 并行度、显存占比或 CUDA 图批大小）。

.. note::

   在 RL 训练中开启投机解码时，SGLang 接受阈值须保持默认或设为 ``1.0``；为保证 rollout 采样无偏，系统会拒绝其他值。仅 Megatron Qwen3.5 开启 ``actor.model.load_mtp: true`` 时会从 actor 同步 draft 权重；其他模型的 draft 权重直接从 checkpoint 加载，并在显存卸载与恢复期间自动保留。

**vLLM 后端（``rollout.vllm``）：**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``rollout.vllm.attention_backend``
     - 注意力后端（``FLASH_ATTN`` 或 ``XFORMERS``）。
   * - ``rollout.vllm.enable_chunked_prefill``
     - 启用分块预填充。
   * - ``rollout.vllm.enable_prefix_caching``
     - 启用前缀缓存。
   * - ``rollout.vllm.enable_flash_infer_sampler``
     - 使用 FlashInfer 进行采样。
   * - ``rollout.vllm.max_num_batched_tokens``
     - 一起批处理的最大 token 数；``null`` 时使用 vLLM 默认值。

``rollout.group_name``、``rollout.gpu_memory_utilization`` 与 ``rollout.model.*``
为共享键，在 :doc:`basic_config` 中说明。

data
---------------

.. code:: yaml

  data:
    type: math
    dataset_name: boba
    max_prompt_length: 1024
    filter_prompt_by_length: True
    rollout_batch_size: 512
    val_rollout_batch_size: null
    num_workers: 2
    prompt_key: prompt
    answer_key: solutions
    apply_chat_template: False
    shuffle: True
    validation_shuffle: True
    seed: 1234
    train_data_paths: ["/dataset/boba/AReaL-boba-106k.jsonl"]
    val_data_paths: ["/dataset/boba/AReaL-boba-106k.jsonl"]

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``data.type``
     - 数据集/任务族（例如 ``math``）。
   * - ``data.dataset_name``
     - 用于选择预处理/格式化的数据集标识。
   * - ``data.max_prompt_length``
     - prompt 允许的最大 token 数。
   * - ``data.filter_prompt_by_length``
     - 丢弃长度超过 ``max_prompt_length`` 的 prompt，而非截断。
   * - ``data.rollout_batch_size``
     - 跨引擎的全局 rollout 批大小。
   * - ``data.val_rollout_batch_size``
     - 全局验证 rollout 批大小；``null`` 时回退到 ``data.rollout_batch_size``。
   * - ``data.num_workers``
     - 每个 Actor rank 的数据加载 worker 数。
   * - ``data.prompt_key``
     - 存储 prompt 文本的 JSONL 键。
   * - ``data.answer_key``
     - 存储参考答案/解答的 JSONL 键。
   * - ``data.apply_chat_template``
     - 在 token 化前用分词器的对话模板包裹 prompt。
   * - ``data.shuffle``
     - 每个 epoch 打乱训练数据。
   * - ``data.validation_shuffle``
     - 打乱验证数据。
   * - ``data.seed``
     - 加载器与采样的随机种子。
   * - ``data.train_data_paths``
     - 训练 JSONL 文件路径列表。
   * - ``data.val_data_paths``
     - 验证 JSONL 文件路径列表。

actor
---------------

.. code:: yaml

  actor:
    training_backend: megatron
    mcore_gpt: True
    spec_name: decoder_gpt

    offload_optimizer: True
    offload_weight: True
    offload_grad: True

    enable_dp_load_balance: False
    calculate_flops: False
    seed: 1234
    use_fp32_head: False

    model:
      precision: fp16
      add_bias_linear: False

      tensor_model_parallel_size: 1
      pipeline_model_parallel_size: 1

      activation: swiglu
      sequence_parallel: True

      recompute_method: block
      recompute_granularity: full
      recompute_num_layers: 20

      seq_length: ${runner.seq_length}
      encoder_seq_length: ${runner.seq_length}

      normalization: rmsnorm
      position_embedding_type: rope

      apply_rope_fusion: True
      bias_dropout_fusion: False
      persist_layer_norm: False
      bias_activation_fusion: False
      attention_softmax_in_fp32: True
      batch_p2p_comm: False
      variable_seq_lengths: True
      gradient_accumulation_fusion: False
      moe_token_dispatcher_type: alltoall
      use_cpu_initialization: False
      lm_head_chunk_size: 0

    optim:
      optimizer: adam
      bf16: False
      fp16: True
      lr: 2e-05
      adam_beta1: 0.9
      adam_beta2: 0.95
      adam_eps: 1.0e-05
      min_lr: 2.0e-6
      weight_decay: 0.05
      use_distributed_optimizer: True
      overlap_grad_reduce: False
      overlap_param_gather: False
      optimizer_enable_pin: false
      overlap_param_gather_with_optimizer_step: False
      clip_grad: 0.8
      loss_scale: 65536

    lr_sched:
      lr_warmup_fraction: 0.01
      lr_warmup_init: 0.0
      lr_warmup_iters: 0
      max_lr: 2.0e-5
      min_lr: 0.0
      lr_decay_style: constant
      lr_decay_iters: 10

    tokenizer:
      tokenizer_model: /path/to/model/DeepSeek-R1-Distill-Qwen-1.5B/
      use_fast: False
      trust_remote_code: True
      padding_side: 'right'

    megatron:
      ddp_bucket_size: null
      distributed_backend: nccl # 'nccl' 或 'gloo'
      distributed_timeout_minutes: 30
      ckpt_format: torch
      use_dist_ckpt: False
      tp_comm_bootstrap_backend: nccl
      tp_comm_overlap_cfg: null
      use_hf_ckpt: True
      use_profiler: False

      ckpt_convertor: # 检查点转换器的配置
        model: DeepSeek-R1-Distill-Qwen-1.5B
        hf_model_path: ${rollout.model.model_path}
        save_path: ${runner.output_dir}/${runner.experiment_name}/converted_ckpts/actor
        use_gpu_num: 0
        use_gpu_index: null
        process_num: 16
        tensor_model_parallel_size: ${actor.model.tensor_model_parallel_size}
        pipeline_model_parallel_size: ${actor.model.pipeline_model_parallel_size}

    fsdp_config:
      strategy: "fsdp"
      sharding_strategy: "no_shard"

      cpu_offload: False
      offload_pin_memory: False
      reshard_after_forward: True
      activation_cpu_offload: False
      activation_cpu_offload_pin_memory: True
      activation_cpu_offload_gpu_limit_gb: 0.0
      activation_cpu_offload_pinned_pool_gb: null

      enable_gradient_accumulation: True
      forward_prefetch: False
      limit_all_gathers: False
      backward_prefetch: null
      use_orig_params: False
      use_liger_kernel: False

      mixed_precision:
        param_dtype: ${actor.model.precision}
        reduce_dtype: ${actor.model.precision}
        buffer_dtype: ${actor.model.precision}
        fp32_modules: null
        fp32_modules_tf32: null
        fp32_residual: False

      amp_autocast:
        enabled: False
        precision: "bf16"

      grad_scaler:
        enabled: False

**顶层**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.training_backend``
     - 训练后端（``megatron`` 或 ``fsdp``）。
   * - ``actor.mcore_gpt``
     - 使用 Megatron-Core GPT 栈。
   * - ``actor.spec_name``
     - 模型 spec/预设名称（例如仅解码器 GPT）。
   * - ``actor.offload_optimizer``
     - 将优化器状态卸载到 CPU 以降低显存。
   * - ``actor.offload_weight``
     - 在可能时将模型权重卸载到 CPU。
   * - ``actor.offload_grad``
     - 将梯度卸载到 CPU 以降低显存。
   * - ``actor.enable_dp_load_balance``
     - 启用数据并行负载均衡。
   * - ``actor.calculate_flops``
     - 计算并记录 FLOPs 以供性能分析。
   * - ``actor.seed``
     - 用于可复现性的全局随机种子。
   * - ``actor.use_fp32_head``
     - 布尔值，默认 ``false``。在训练与推理/重计算阶段（同时支持 padded 与 ``enable_dynamic_batch_size`` packed 模式）按块以 FP32 计算 LM head 对数概率与熵，避免实例化完整 ``[batch, seq_len, vocab_size]`` logits。要求 ``actor.fsdp_config.strategy: fsdp2``\ （仅支持 reasoning/agentic actor，critic、embodied、SFT 与 offline 配置将报错），且模型需暴露无 bias、未经 LoRA 包装且未启用 ``final_logit_softcapping`` / ``logit_scale`` 的 ``get_output_embeddings()`` 模块。

**模型子节**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.model.precision``
     - 训练的数值精度（例如 ``fp16``）。
   * - ``actor.model.add_bias_linear``
     - 为线性层添加偏置项。
   * - ``actor.model.tensor_model_parallel_size``
     - Actor 的 TP 并行度。
   * - ``actor.model.pipeline_model_parallel_size``
     - Actor 的 PP 并行度。
   * - ``actor.model.activation``
     - 激活函数（例如 ``swiglu``）。
   * - ``actor.model.sequence_parallel``
     - 启用序列并行（需要 TP）。
   * - ``actor.model.recompute_method``
     - 激活重计算策略（例如 ``block``）。
   * - ``actor.model.recompute_granularity``
     - 重计算范围（``full`` 或 ``selective``）。
   * - ``actor.model.recompute_num_layers``
     - 进行检查点/重计算的层数。
   * - ``actor.model.seq_length``
     - 训练的解码器上下文长度。
   * - ``actor.model.encoder_seq_length``
     - 编码器长度（仅解码器模型下与 ``seq_length`` 一致）。
   * - ``actor.model.normalization``
     - 归一化层类型（例如 ``rmsnorm``）。
   * - ``actor.model.position_embedding_type``
     - 位置编码类型（例如 ``rope``）。
   * - ``actor.model.apply_rope_fusion``
     - 在可用时使用融合的 RoPE 内核。
   * - ``actor.model.bias_dropout_fusion``
     - 融合 bias + dropout 内核。
   * - ``actor.model.persist_layer_norm``
     - 以更高精度持久化 LayerNorm 参数。
   * - ``actor.model.bias_activation_fusion``
     - 融合 bias + 激活内核。
   * - ``actor.model.attention_softmax_in_fp32``
     - 以 FP32 计算注意力 softmax 以提升稳定性。
   * - ``actor.model.batch_p2p_comm``
     - 跨层批处理 P2P 通信。
   * - ``actor.model.variable_seq_lengths``
     - 允许每个微批使用可变序列长度。
   * - ``actor.model.gradient_accumulation_fusion``
     - 融合的梯度累积。
   * - ``actor.model.moe_token_dispatcher_type``
     - MoE token 分发器（例如 ``alltoall``）。
   * - ``actor.model.use_cpu_initialization``
     - 在 CPU 上初始化权重以降低显存峰值。
   * - ``actor.model.lm_head_chunk_size``
     - 输出层（LM head）分块计算的每块 token 数，用于降低 actor 计算 log-prob 与训练时的显存峰值（设为正整数开启，如 ``256``，或命令行传入 ``++actor.model.lm_head_chunk_size=256``；``0`` 表示关闭）。仅适用于 Megatron RL actor（含单轮推理与多轮 Agent），且要求 ``algorithm.entropy_bonus=0``。

**优化器**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.optim.optimizer``
     - 优化器选择（``adam``）。
   * - ``actor.optim.bf16`` / ``actor.optim.fp16``
     - 混合精度标志。
   * - ``actor.optim.lr``
     - 基础学习率。
   * - ``actor.optim.adam_beta1`` / ``adam_beta2`` / ``adam_eps``
     - Adam 超参数。
   * - ``actor.optim.min_lr``
     - 最小学习率（用于会衰减到基础学习率以下的调度器）。
   * - ``actor.optim.weight_decay``
     - L2 权重衰减。
   * - ``actor.optim.use_distributed_optimizer``
     - 使用 Megatron 分布式优化器。
   * - ``actor.optim.overlap_grad_reduce``
     - 让梯度规约与反向传播重叠。
   * - ``actor.optim.overlap_param_gather``
     - 让参数 all-gather 与前向传播重叠。
   * - ``actor.optim.optimizer_enable_pin``
     - 固定（pin）优化器内存。
   * - ``actor.optim.overlap_param_gather_with_optimizer_step``
     - 让参数 gather 与优化器步重叠。
   * - ``actor.optim.clip_grad``
     - 全局梯度裁剪范数。
   * - ``actor.optim.loss_scale``
     - 静态 FP16 损失缩放（动态缩放请改用 ``loss_scale_window``）。

**学习率调度**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.lr_sched.lr_warmup_fraction``
     - 预热占总迭代数的比例。
   * - ``actor.lr_sched.lr_warmup_init``
     - 预热期间的初始学习率。
   * - ``actor.lr_sched.lr_warmup_iters``
     - 预热迭代数（> 0 时覆盖比例设置）。
   * - ``actor.lr_sched.max_lr`` / ``min_lr``
     - 调度器的学习率上下界。
   * - ``actor.lr_sched.lr_decay_style``
     - 衰减策略（例如 ``constant``）。
   * - ``actor.lr_sched.lr_decay_iters``
     - 总衰减迭代数。

**分词器**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.tokenizer.tokenizer_model``
     - 分词器的路径/名称。
   * - ``actor.tokenizer.use_fast``
     - 使用 HuggingFace 快速分词器。
   * - ``actor.tokenizer.trust_remote_code``
     - 允许自定义分词器代码。
   * - ``actor.tokenizer.padding_side``
     - ``left`` 或 ``right`` 填充。

**Megatron 集成**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.megatron.ddp_bucket_size``
     - DDP 梯度分桶大小。
   * - ``actor.megatron.distributed_backend``
     - 分布式后端（``nccl`` 或 ``gloo``）。
   * - ``actor.megatron.distributed_timeout_minutes``
     - 后端通信超时。
   * - ``actor.megatron.ckpt_format``
     - checkpoint 格式：``use_dist_ckpt`` 为 ``true`` 时默认为 ``torch_dist``，否则为 ``torch``；显式指定时必须与 ``use_dist_ckpt`` 一致。
   * - ``actor.megatron.use_dist_ckpt``
     - 使用分布式（分片）检查点。
   * - ``actor.megatron.async_save``
     - 布尔值，默认 ``false``。后台异步写入 checkpoint（需 ``runner.task_type: reasoning`` 且 ``use_dist_ckpt: true``）。详见 :doc:`resume`。
   * - ``actor.megatron.async_strategy``
     - 异步保存队列策略，仅支持 ``mcore``\ （默认）。
   * - ``actor.megatron.ckpt_fully_parallel_save``
     - 布尔值，默认 ``false``。在数据并行 rank 间并行保存分布式 checkpoint。
   * - ``actor.megatron.ckpt_fully_parallel_save_process_group``
     - 开启全并行保存后，默认由数据并行组（``dp``）分担写盘任务。Megatron-Core 0.17 及以上版本支持改用专家数据并行组（``ep_dp``）。
   * - ``actor.megatron.dist_ckpt_strictness``
     - 加载分布式 checkpoint 时，默认值 ``assume_ok_unexpected`` 会跳过对 key 的预检查。设为 ``raise_all`` 后，缺少或多出 key 都会报错。
   * - ``actor.megatron.save_hf_ckpt``
     - 布尔值，默认 ``true``。使用 Megatron-Bridge 定期保存时同时导出 Hugging Face 权重。
   * - ``actor.megatron.tp_comm_bootstrap_backend``
     - 用于 TP 引导的后端（例如 ``nccl``）。
   * - ``actor.megatron.tp_comm_overlap_cfg``
     - TP 通信/计算重叠的 YAML 路径。
   * - ``actor.megatron.use_hf_ckpt``
     - 从 HuggingFace 检查点转换/加载以进行训练。
   * - ``actor.megatron.use_profiler``
     - 训练期间启用 Torch profiler（会影响性能）。

**Megatron 检查点转换器（``actor.megatron.ckpt_convertor``）**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.megatron.ckpt_convertor.model``
     - 转换器元数据使用的模型名称。
   * - ``actor.megatron.ckpt_convertor.hf_model_path``
     - 源 HF 模型路径。
   * - ``actor.megatron.ckpt_convertor.save_path``
     - 转换后 Megatron 检查点的目标目录。
   * - ``actor.megatron.ckpt_convertor.use_gpu_num``
     - 用于转换的 GPU 数量。
   * - ``actor.megatron.ckpt_convertor.use_gpu_index``
     - 使用的具体 GPU 索引。
   * - ``actor.megatron.ckpt_convertor.process_num``
     - 用于转换的 CPU 进程数。
   * - ``actor.megatron.ckpt_convertor.tensor_model_parallel_size``
     - 转换后检查点的 TP 并行度。
   * - ``actor.megatron.ckpt_convertor.pipeline_model_parallel_size``
     - 转换后检查点的 PP 并行度。

**FSDP 集成（``actor.fsdp_config``）**

当 ``actor.training_backend`` 为 ``fsdp`` 时使用。

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``actor.fsdp_config.strategy``
     - FSDP 策略：``fsdp`` 或 ``fsdp2``\ （不区分大小写）。
   * - ``actor.fsdp_config.async_save``
     - 布尔值，默认 ``false``。后台异步写入 actor 的 DCP checkpoint（需 ``runner.task_type: reasoning``；开启 EMA 时自动回退为同步保存）。详见 :doc:`resume`。
   * - ``actor.fsdp_config.async_save_pinned_memory``
     - 布尔值，默认 ``true``。为异步保存缓冲区使用固定（pinned）CPU 内存。
   * - ``actor.fsdp_config.async_save_thread_count``
     - 整数（>= 1），默认 ``1``。每个 rank 异步写入 DCP 时的写盘线程数。
   * - ``actor.fsdp_config.save_full_model_weights``
     - 布尔值，默认 ``true``。定期保存时导出完整模型权重。
   * - ``actor.fsdp_config.sharding_strategy``
     - 分片策略：``full_shard``、``shard_grad_op``、``hybrid_shard`` 或 ``no_shard``。
   * - ``actor.fsdp_config.cpu_offload``
     - FSDP2：参数保留在 CPU，仅在需要时移到 GPU。
   * - ``actor.fsdp_config.offload_pin_memory``
     - FSDP2：使用固定（pinned）CPU 内存（仅当 ``cpu_offload`` 为 True）以加快传输。
   * - ``actor.fsdp_config.reshard_after_forward``
     - FSDP2：前向后重新分片参数以节省显存。
   * - ``actor.fsdp_config.activation_cpu_offload``
     - 布尔值，默认 ``false``。在 actor 前向/反向期间将较大的保存激活卸载到固定内存（pinned CPU）slab 池（适用于超长多模态序列；内部默认最小卸载张量阈值为 1 MiB、单个 slab 上限为 4 GiB）。
   * - ``actor.fsdp_config.activation_cpu_offload_pin_memory``
     - 布尔值，默认 ``true``。启用 ``activation_cpu_offload`` 时使用可复用的固定内存（pinned）主机 slab 池。
   * - ``actor.fsdp_config.activation_cpu_offload_gpu_limit_gb``
     - 浮点数（单位 GiB），默认 ``0.0``。已分配显存超过该阈值后才触发激活卸载（``0.0`` 表示立即卸载）。
   * - ``actor.fsdp_config.activation_cpu_offload_pinned_pool_gb``
     - 可选浮点数（单位 GiB），默认 ``null``。限制激活卸载池占用的固定主机内存总上限。设为 ``null`` 时自动计算单 rank 有界默认值（最高占宿主机内存的 35% 按本机 rank 数均分，上限 128 GiB、下限 256 MiB；无法获取宿主机内存时回退为 16 GiB）。
   * - ``actor.fsdp_config.enable_gradient_accumulation``
     - 仅在最后一个微批后进行通信/更新。以显存换训练速度。
   * - ``actor.fsdp_config.forward_prefetch``
     - FSDP：在前向期间预取下一次 all-gather（更多显存，更好重叠）。
   * - ``actor.fsdp_config.limit_all_gathers``
     - FSDP：限制并发 all-gather（CPU/内存受限时建议开启）。
   * - ``actor.fsdp_config.backward_prefetch``
     - FSDP：反向中的预取策略（``null`` / ``pre`` / ``post``）。
   * - ``actor.fsdp_config.use_orig_params``
     - FSDP：暴露原始（未展平）参数；兼容性更好，但通信开销更大。
   * - ``actor.fsdp_config.use_liger_kernel``
     - 使用 Liger 内核（目前支持 Qwen2.5 / Qwen2.5-VL）以降低显存并加速训练。
   * - ``actor.fsdp_config.mixed_precision.param_dtype``
     - 参数数据类型。
   * - ``actor.fsdp_config.mixed_precision.reduce_dtype``
     - 规约数据类型。
   * - ``actor.fsdp_config.mixed_precision.buffer_dtype``
     - 缓冲区数据类型。
   * - ``actor.fsdp_config.mixed_precision.fp32_modules``
     - 可选的点分隔 ``nn.Module`` 路径列表（默认 ``null``，要求 ``strategy: fsdp2``），将匹配的子模块保持在 FP32 并禁用 AMP autocast、启用 SDPA 注意力（例如 VLM 视觉编码器配置 ``["model.visual"]``）。未命中任何子模块或存在跨分片边界共享（tied）权重时将在 wrap 阶段直接报错。
   * - ``actor.fsdp_config.mixed_precision.fp32_modules_tf32``
     - 可选布尔值（默认 ``null``）。与 ``fp32_modules`` 配合显式设置时，会修改进程级 ``torch.backends.cuda.matmul.allow_tf32`` 与 ``torch.backends.cudnn.allow_tf32``\ （``true`` 保留 FP32 模块的 TF32 加速；``false`` 强制严格 IEEE FP32；``null`` 保持 PyTorch 默认不变）。
   * - ``actor.fsdp_config.mixed_precision.fp32_residual``
     - 布尔值，默认 ``false``\ （要求 ``strategy: fsdp2``）。在保持线性层以 ``param_dtype``\ （如 BF16）计算的同时，将文本主干的残差流保持在 FP32；仅对 ``text_backbone`` 内的 FSDP2 单元设置 ``cast_forward_inputs=False``，非文本分支（如 BF16 VLM 视觉模块）继续正常转换输入。推荐 VLM 混合精度配置：``actor.model.precision: fp32``\ （保持分片存储权重为 FP32，避免 HF VLM 通过 ``visual.dtype`` 提前将 ``pixel_values`` 截断为 BF16）、``strategy: fsdp2``、``param_dtype: bf16``、``reduce_dtype: fp32``、``fp32_modules: ["model.visual"]``、``fp32_modules_tf32: True``、``fp32_residual: True``、``actor.use_fp32_head: True`` 与 ``rollout.sync_fp32_modules: ["visual", "A_log"]``。
   * - ``actor.fsdp_config.amp_autocast.enabled``
     - 启用自动混合精度（AMP）训练。
   * - ``actor.fsdp_config.amp_autocast.precision``
     - AMP 使用的数值精度。
   * - ``actor.fsdp_config.grad_scaler.enabled``
     - 启用梯度缩放器。

reward
---------------

.. code:: yaml

  reward:
    reward_type: math
    reward_scale: 5.0

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 参数
     - 说明
   * - ``reward.reward_type``
     - 训练使用的奖励类型（例如 ``math``）。
   * - ``reward.reward_scale``
     - 答案正确时获得 ``reward_scale``；错误时获得 ``-reward_scale``。

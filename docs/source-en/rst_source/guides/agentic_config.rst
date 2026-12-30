Agentic Configuration
=====================

This section covers configuration parameters specific to agentic and reasoning RL training
(math reasoning, coding agents, multi-agent systems). These extend the shared
configuration described in :doc:`basic_config`.

runner
---------------

Sequence lengths vary widely in reasoning and multi-turn agent training, so fixed micro-batches either waste GPU memory or trigger OOM. Set ``runner.enable_dynamic_batch_size: True`` and tune ``runner.max_tokens_per_mbs`` to fit GPU memory—RLinf packs variable-length sequences dynamically on both Megatron and FSDP without changing built-in loss objectives or monitoring metrics.

.. code:: yaml

  runner:
    enable_dynamic_batch_size: False
    max_tokens_per_mbs: 2048

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``runner.enable_dynamic_batch_size``
     - Pack variable-length sequences dynamically into micro-batches (supported by Megatron actors/critics and FSDP actors).
   * - ``runner.max_tokens_per_mbs``
     - Maximum number of tokens packed into one micro-batch when dynamic batching is enabled.

.. dropdown:: Choosing Loss Weighting and Allowed Config Combinations

   Dynamic batching is purely a memory and throughput optimization—switching it on does not change any built-in ``algorithm.loss_agg_func`` objective:

   - **Single-turn actors and critics**: ``token-mean`` weights every valid token equally across the minibatch, while ``seq-mean-*`` weights each sequence equally. Set ``algorithm.loss_agg_func: "seq-mean-token-mean"`` if you want per-sequence GRPO weighting.
   - **Multi-agent training**: When ``algorithm.loss_scales`` is configured, or when ``actor.pack_traj`` packs multiple turns into one sequence (without a critic model), RLinf keeps per-sequence and per-turn weights intact under dynamic batching.
   - **Uniform token weights with trajectory packing**: To weight every action token equally even with ``actor.pack_traj: True``, leave ``algorithm.loss_scales`` empty and set ``algorithm.use_valid_token_scale: True``.
   - **Unsupported combinations**: ``algorithm.use_valid_token_scale: True`` requires ``token-mean``, a non-embodied ``runner.task_type``, and empty ``algorithm.loss_scales``; enabling ``critic.use_critic_model`` also rejects non-empty loss scales.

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

   * - Parameter
     - Description
   * - ``algorithm.n_minibatches``
     - Number of gradient updates per batch.
   * - ``algorithm.training_batch_size_per_gpu``
     - Micro-batch size on each actor GPU.
   * - ``algorithm.rollout_batch_size_per_gpu``
     - Inference micro-batch per GPU; ``null`` divides the global rollout batch
       evenly across inference instances.
   * - ``algorithm.recompute_logprobs``
     - Recompute log-probs in the training engine instead of trusting the rollout
       engine's values.
   * - ``algorithm.shuffle_rollout``
     - Shuffle rollout samples before the optimization step.
   * - ``algorithm.clip_ratio_low`` / ``clip_ratio_high``
     - Asymmetric PPO clip bounds; ``null`` falls back to ``ratio_clip_eps``
       (see :doc:`basic_config`).
   * - ``algorithm.grpo_std_floor``
     - Optional non-negative float (default ``null``). Lower-bounds the
       within-group reward standard deviation before dividing in GRPO advantage
       normalization, preventing noisy advantage amplification when a group's
       rewards nearly collapse. Must be finite and ``>= 0`` (validated at config
       load).
   * - ``algorithm.sampling_params.max_new_tokens``
     - Max generated tokens; computed from ``runner.seq_length`` and
       ``data.max_prompt_length``.
   * - ``algorithm.sampling_params.min_new_tokens``
     - Minimum generated tokens.

Shared loss/advantage keys (``loss_type``, ``adv_type``, ``kl_beta``,
``ratio_clip_eps``, ``group_size``, ``sampling_params.temperature``, …) are
documented in :doc:`basic_config`.

rollout
---------------

.. code:: yaml

  rollout:
    rollout_backend: sglang       # [sglang, vllm]

    enforce_eager: False
    distributed_executor_backend: mp   # ray or mp
    disable_log_stats: False
    detokenize: False
    padding: null                 # tokenizer.pad_token_id if null
    eos: null                     # tokenizer.eos_token_id if null

    tensor_parallel_size: 1
    pipeline_parallel_size: 1

    return_logprobs: ${not:${algorithm.recompute_logprobs}}

    validate_weight: False
    validate_save_dir: null
    print_outputs: False

    max_running_requests: 64
    cuda_graph_max_bs: 128
    sync_fp32_modules: null       # SGLang + FSDP actor only; e.g. ["visual", "A_log"]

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

   * - Parameter
     - Description
   * - ``rollout.rollout_backend``
     - Generation backend to use (``sglang`` or ``vllm``). Selects which of the
       ``sglang`` / ``vllm`` sub-blocks applies.
   * - ``rollout.enforce_eager``
     - If True, disable CUDA-graph capture to shorten warm-up.
   * - ``rollout.distributed_executor_backend``
     - Backend for launching rollout workers (``mp`` or ``ray``).
   * - ``rollout.disable_log_stats``
     - Suppress periodic backend stats logging.
   * - ``rollout.detokenize``
     - Detokenize outputs for debugging (RL usually uses token ids only).
   * - ``rollout.padding``
     - Pad token id override; ``null`` uses ``tokenizer.pad_token_id``.
   * - ``rollout.eos``
     - EOS token id override; ``null`` uses ``tokenizer.eos_token_id``.
   * - ``rollout.tensor_parallel_size``
     - TP degree inside the generation backend. See :doc:`5D`.
   * - ``rollout.pipeline_parallel_size``
     - PP degree inside the generation backend. See :doc:`5D`.
   * - ``rollout.return_logprobs``
     - Whether the engine returns log-probs; defaults to the negation of
       ``algorithm.recompute_logprobs``.
   * - ``rollout.validate_weight``
     - Send full weights once for cross-check/validation.
   * - ``rollout.validate_save_dir``
     - Directory to store weights for comparison when validation is enabled.
   * - ``rollout.print_outputs``
     - Print token ids/texts from the engine for debugging.
   * - ``rollout.max_running_requests``
     - Max concurrent decode requests.
   * - ``rollout.cuda_graph_max_bs``
     - Max batch size eligible for CUDA graph.
   * - ``rollout.sync_fp32_modules``
     - Optional list of dot-delimited parameter/module path components (default
       ``null``) whose tensors remain in FP32 when syncing weights from an FSDP
       actor to an SGLang rollout engine (for example ``["visual", "A_log"]`` to
       preserve VLM vision towers and Mamba/GDN ``A_log`` decay parameters).
       Unlike ``actor.fsdp_config.mixed_precision.fp32_modules`` (which matches
       ``nn.Module`` paths), this matches full HF parameter names (so leaf
       parameters such as ``A_log`` are supported). Supported only when
       ``rollout.rollout_backend: sglang`` and ``actor.training_backend: fsdp``.

**SGLang backend (``rollout.sglang``):**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``rollout.sglang.backend_type``
     - Launch SGLang as a managed HTTP subprocess (``server``, recommended) or in-process (``engine``, default for legacy synchronous configs). Required to be ``server`` for async training, :doc:`session_server`, and ``rollout.sglang.env``.
   * - ``rollout.sglang.attention_backend``
     - Attention kernel backend (``flashinfer`` or ``triton``).
   * - ``rollout.sglang.decode_log_interval``
     - Interval (in steps) for SGLang to log decode stats.
   * - ``rollout.sglang.use_torch_compile``
     - Enable ``torch.compile`` inside SGLang.
   * - ``rollout.sglang.torch_compile_max_bs``
     - Max batch size eligible for ``torch.compile``.
   * - ``rollout.sglang.env``
     - String key-value environment variables for ``server`` subprocesses (quote numbers such as ``"1"`` in YAML). When :doc:`session_server` is enabled, set ``session_server.engine_keep_alive_s`` instead of ``SGLANG_TIMEOUT_KEEP_ALIVE``.
   * - ``rollout.sglang.<option>``
     - Additional SGLang options, forwarded in both ``engine`` and ``server`` modes and checked against the installed SGLang version when rollout workers initialize.

Example ``rollout.sglang`` tuning block:

.. code:: yaml

  rollout:
    sglang:
      backend_type: server
      attention_backend: flashinfer
      # Speculative decoding (checkpoints with NEXTN / MTP draft heads only)
      # speculative_algorithm: NEXTN
      # speculative_eagle_topk: 1
      # speculative_num_steps: 3
      # speculative_num_draft_tokens: 4
      # speculative_attention_mode: decode
      # Hybrid Mamba cache tuning (hybrid Mamba models only)
      # max_mamba_cache_size: 160
      # mamba_scheduler_strategy: extra_buffer   # mamba_radix_cache_strategy on SGLang 0.5.22+
      # Subprocess environment variables (supported with backend_type: server)
      # env:
      #   SGLANG_MM_PRECOMPUTE_HASH: "1"

Do not set runtime-assigned or RLinf-managed fields (such as ``host``, ``port``, ``pp_size``, or ``load_format``) or options already managed at the top level of ``rollout`` (such as tensor parallelism, GPU memory utilization, or CUDA graph batch size).

.. note::

   For speculative decoding in RL training, leave SGLang's acceptance thresholds unset or set them to ``1.0``; RLinf rejects other values to keep rollout sampling unbiased. Only Megatron Qwen3.5 with ``actor.model.load_mtp: true`` syncs draft weights from the actor. For other models, RLinf loads draft weights from the checkpoint and preserves them across GPU memory offload and resume.

**vLLM backend (``rollout.vllm``):**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``rollout.vllm.attention_backend``
     - Attention backend (``FLASH_ATTN`` or ``XFORMERS``).
   * - ``rollout.vllm.enable_chunked_prefill``
     - Enable chunked prefill.
   * - ``rollout.vllm.enable_prefix_caching``
     - Enable prefix caching.
   * - ``rollout.vllm.enable_flash_infer_sampler``
     - Use FlashInfer for sampling.
   * - ``rollout.vllm.max_num_batched_tokens``
     - Maximum tokens batched together; ``null`` uses the vLLM default.

``rollout.group_name``, ``rollout.gpu_memory_utilization``, and ``rollout.model.*``
are shared keys documented in :doc:`basic_config`.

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

   * - Parameter
     - Description
   * - ``data.type``
     - Dataset/task family (e.g., ``math``).
   * - ``data.dataset_name``
     - Dataset identifier used to select preprocessing/formatting.
   * - ``data.max_prompt_length``
     - Maximum tokens allowed for prompts.
   * - ``data.filter_prompt_by_length``
     - Drop prompts longer than ``max_prompt_length`` instead of truncating.
   * - ``data.rollout_batch_size``
     - Global rollout batch size across engines.
   * - ``data.val_rollout_batch_size``
     - Global validation rollout batch size; ``null`` falls back to
       ``data.rollout_batch_size``.
   * - ``data.num_workers``
     - Data-loader workers per actor rank.
   * - ``data.prompt_key``
     - JSONL key that stores the prompt text.
   * - ``data.answer_key``
     - JSONL key that stores the reference answer/solution.
   * - ``data.apply_chat_template``
     - Wrap prompts with the tokenizer chat template before tokenizing.
   * - ``data.shuffle``
     - Shuffle training data each epoch.
   * - ``data.validation_shuffle``
     - Shuffle validation data.
   * - ``data.seed``
     - RNG seed for loaders and sampling.
   * - ``data.train_data_paths``
     - List of training JSONL file paths.
   * - ``data.val_data_paths``
     - List of validation JSONL file paths.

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
      distributed_backend: nccl # 'nccl' or 'gloo'
      distributed_timeout_minutes: 30
      ckpt_format: torch
      use_dist_ckpt: False
      tp_comm_bootstrap_backend: nccl
      tp_comm_overlap_cfg: null
      use_hf_ckpt: True
      use_profiler: False

      ckpt_convertor: # config for the checkpoint convertor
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

**Top-level**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.training_backend``
     - Training backend (``megatron`` or ``fsdp``).
   * - ``actor.mcore_gpt``
     - Use the Megatron-Core GPT stack.
   * - ``actor.spec_name``
     - Model spec/preset name (e.g., decoder-only GPT).
   * - ``actor.offload_optimizer``
     - Offload optimizer state to CPU to reduce GPU memory.
   * - ``actor.offload_weight``
     - Offload model weights to CPU when possible.
   * - ``actor.offload_grad``
     - Offload gradients to CPU to reduce GPU memory.
   * - ``actor.enable_dp_load_balance``
     - Enable data-parallel load balancing.
   * - ``actor.calculate_flops``
     - Compute and log FLOPs for profiling.
   * - ``actor.seed``
     - Global seed for reproducibility.
   * - ``actor.use_fp32_head``
     - Boolean, default ``false``. Compute LM-head log-probs and entropy in
       FP32 chunks without materializing full ``[batch, seq_len, vocab_size]``
       logits across both padded and packed (``enable_dynamic_batch_size``)
       training and inference/recompute passes. Requires
       ``actor.fsdp_config.strategy: fsdp2`` (reasoning/agentic actors only;
       rejected on critic, embodied, SFT, and offline configs) and a model
       exposing an unbiased ``get_output_embeddings()`` module without LoRA
       wrapping, ``final_logit_softcapping``, or ``logit_scale``.

**Model sub-section**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.model.precision``
     - Numerical precision for training (e.g., ``fp16``).
   * - ``actor.model.add_bias_linear``
     - Add bias terms to linear layers.
   * - ``actor.model.tensor_model_parallel_size``
     - TP degree for the actor.
   * - ``actor.model.pipeline_model_parallel_size``
     - PP degree for the actor.
   * - ``actor.model.activation``
     - Activation function (e.g., ``swiglu``).
   * - ``actor.model.sequence_parallel``
     - Enable sequence parallelism (requires TP).
   * - ``actor.model.recompute_method``
     - Activation-recompute strategy (e.g., ``block``).
   * - ``actor.model.recompute_granularity``
     - Recompute scope (``full`` or ``selective``).
   * - ``actor.model.recompute_num_layers``
     - Number of layers to checkpoint/recompute.
   * - ``actor.model.seq_length``
     - Decoder context length for training.
   * - ``actor.model.encoder_seq_length``
     - Encoder length (mirrors ``seq_length`` for decoder-only models).
   * - ``actor.model.normalization``
     - Norm-layer type (e.g., ``rmsnorm``).
   * - ``actor.model.position_embedding_type``
     - Positional-embedding type (e.g., ``rope``).
   * - ``actor.model.apply_rope_fusion``
     - Use fused RoPE kernels if available.
   * - ``actor.model.bias_dropout_fusion``
     - Fuse bias + dropout kernels.
   * - ``actor.model.persist_layer_norm``
     - Persist LayerNorm params in higher precision.
   * - ``actor.model.bias_activation_fusion``
     - Fuse bias + activation kernels.
   * - ``actor.model.attention_softmax_in_fp32``
     - Compute attention softmax in FP32 for stability.
   * - ``actor.model.batch_p2p_comm``
     - Batch P2P communications across layers.
   * - ``actor.model.variable_seq_lengths``
     - Allow variable sequence lengths per micro-batch.
   * - ``actor.model.gradient_accumulation_fusion``
     - Fused gradient accumulation.
   * - ``actor.model.moe_token_dispatcher_type``
     - MoE token dispatcher (e.g., ``alltoall``).
   * - ``actor.model.use_cpu_initialization``
     - Initialize weights on CPU to reduce GPU spikes.
   * - ``actor.model.lm_head_chunk_size``
     - Tokens per LM head chunk to lower peak GPU memory during actor log-prob and training passes (positive integer, e.g., ``256``, or CLI ``++actor.model.lm_head_chunk_size=256``; ``0`` disables). Megatron RL actors only (single-turn reasoning and multi-turn agents); requires ``algorithm.entropy_bonus=0``.

**Optimizer**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.optim.optimizer``
     - Optimizer choice (``adam``).
   * - ``actor.optim.bf16`` / ``actor.optim.fp16``
     - Mixed-precision flags.
   * - ``actor.optim.lr``
     - Base learning rate.
   * - ``actor.optim.adam_beta1`` / ``adam_beta2`` / ``adam_eps``
     - Adam hyper-parameters.
   * - ``actor.optim.min_lr``
     - Minimum LR (for schedulers that decay below the base LR).
   * - ``actor.optim.weight_decay``
     - L2 weight decay.
   * - ``actor.optim.use_distributed_optimizer``
     - Use the Megatron distributed optimizer.
   * - ``actor.optim.overlap_grad_reduce``
     - Overlap gradient reduction with the backward pass.
   * - ``actor.optim.overlap_param_gather``
     - Overlap parameter all-gather with the forward pass.
   * - ``actor.optim.optimizer_enable_pin``
     - Pin optimizer memory.
   * - ``actor.optim.overlap_param_gather_with_optimizer_step``
     - Overlap param gather with the optimizer step.
   * - ``actor.optim.clip_grad``
     - Global gradient-clipping norm.
   * - ``actor.optim.loss_scale``
     - Static FP16 loss scale (use ``loss_scale_window`` instead for dynamic
       scaling).

**LR schedule**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.lr_sched.lr_warmup_fraction``
     - Warm-up as a fraction of total iterations.
   * - ``actor.lr_sched.lr_warmup_init``
     - Initial LR value during warm-up.
   * - ``actor.lr_sched.lr_warmup_iters``
     - Warm-up iterations (overrides the fraction when > 0).
   * - ``actor.lr_sched.max_lr`` / ``min_lr``
     - LR bounds for the scheduler.
   * - ``actor.lr_sched.lr_decay_style``
     - Decay policy (e.g., ``constant``).
   * - ``actor.lr_sched.lr_decay_iters``
     - Total decay iterations.

**Tokenizer**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.tokenizer.tokenizer_model``
     - Path/name of the tokenizer.
   * - ``actor.tokenizer.use_fast``
     - Use the HuggingFace fast tokenizer.
   * - ``actor.tokenizer.trust_remote_code``
     - Allow custom tokenizer code.
   * - ``actor.tokenizer.padding_side``
     - ``left`` or ``right`` padding.

**Megatron integration**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.megatron.ddp_bucket_size``
     - DDP gradient bucket size.
   * - ``actor.megatron.distributed_backend``
     - Distributed backend (``nccl`` or ``gloo``).
   * - ``actor.megatron.distributed_timeout_minutes``
     - Backend communication timeout.
   * - ``actor.megatron.ckpt_format``
     - Checkpoint format: defaults to ``torch_dist`` when ``use_dist_ckpt`` is ``true`` and ``torch`` otherwise. If set explicitly, it must match ``use_dist_ckpt``.
   * - ``actor.megatron.use_dist_ckpt``
     - Use distributed (sharded) checkpointing.
   * - ``actor.megatron.async_save``
     - Boolean, default ``false``. Write checkpoints in the background (requires ``runner.task_type: reasoning`` and ``use_dist_ckpt: true``). See :doc:`resume`.
   * - ``actor.megatron.async_strategy``
     - Async queue strategy. RLinf supports only ``mcore`` (default).
   * - ``actor.megatron.ckpt_fully_parallel_save``
     - Boolean, default ``false``. Distribute checkpoint writes across data-parallel ranks.
   * - ``actor.megatron.ckpt_fully_parallel_save_process_group``
     - With fully parallel saves enabled, the data-parallel group (``dp``) shares the writes by default. Set ``ep_dp`` to use the expert data-parallel group on Megatron-Core 0.17 or later.
   * - ``actor.megatron.dist_ckpt_strictness``
     - Controls how Megatron handles key mismatches when loading distributed checkpoints. The default ``assume_ok_unexpected`` skips the upfront key check. Use ``raise_all`` to fail on missing or extra keys.
   * - ``actor.megatron.save_hf_ckpt``
     - Boolean, default ``true``. Export Hugging Face weights with Megatron-Bridge on periodic saves.
   * - ``actor.megatron.tp_comm_bootstrap_backend``
     - Backend used for TP bootstrap (e.g., ``nccl``).
   * - ``actor.megatron.tp_comm_overlap_cfg``
     - YAML path for TP comm/compute overlap.
   * - ``actor.megatron.use_hf_ckpt``
     - Convert/load from a HuggingFace checkpoint for training.
   * - ``actor.megatron.use_profiler``
     - Enable the Torch profiler during training (affects performance).

**Megatron checkpoint converter (``actor.megatron.ckpt_convertor``)**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.megatron.ckpt_convertor.model``
     - Model name for the converter metadata.
   * - ``actor.megatron.ckpt_convertor.hf_model_path``
     - Source HF model path.
   * - ``actor.megatron.ckpt_convertor.save_path``
     - Target directory for the converted Megatron checkpoint.
   * - ``actor.megatron.ckpt_convertor.use_gpu_num``
     - Number of GPUs to use for conversion.
   * - ``actor.megatron.ckpt_convertor.use_gpu_index``
     - Specific GPU index to use.
   * - ``actor.megatron.ckpt_convertor.process_num``
     - CPU processes for conversion work.
   * - ``actor.megatron.ckpt_convertor.tensor_model_parallel_size``
     - TP degree for the converted checkpoint.
   * - ``actor.megatron.ckpt_convertor.pipeline_model_parallel_size``
     - PP degree for the converted checkpoint.

**FSDP integration (``actor.fsdp_config``)**

Used when ``actor.training_backend`` is ``fsdp``.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``actor.fsdp_config.strategy``
     - FSDP strategy: ``fsdp`` or ``fsdp2`` (case-insensitive).
   * - ``actor.fsdp_config.async_save``
     - Boolean, default ``false``. Write actor DCP checkpoints in the background (requires ``runner.task_type: reasoning``; falls back to synchronous saves when EMA is enabled). See :doc:`resume`.
   * - ``actor.fsdp_config.async_save_pinned_memory``
     - Boolean, default ``true``. Use pinned CPU memory for async checkpoint staging buffers.
   * - ``actor.fsdp_config.async_save_thread_count``
     - Integer >= 1, default ``1``. Number of writer threads per rank for asynchronous DCP saves.
   * - ``actor.fsdp_config.save_full_model_weights``
     - Boolean, default ``true``. Export full model weights on periodic saves.
   * - ``actor.fsdp_config.sharding_strategy``
     - Sharding strategy: ``full_shard``, ``shard_grad_op``, ``hybrid_shard``, or
       ``no_shard``.
   * - ``actor.fsdp_config.cpu_offload``
     - FSDP2: keep parameters on CPU, moving them to GPU only when needed.
   * - ``actor.fsdp_config.offload_pin_memory``
     - FSDP2: use pinned CPU memory (only when ``cpu_offload`` is True) for faster
       transfers.
   * - ``actor.fsdp_config.reshard_after_forward``
     - FSDP2: re-shard parameters after the forward pass to save GPU memory.
   * - ``actor.fsdp_config.activation_cpu_offload``
     - Boolean, default ``false``. Offload large saved forward activations to a
       pinned host slab pool during actor forward/backward passes (useful for
       very long multimodal sequences; internal defaults use a 1 MiB minimum
       tensor threshold and 4 GiB slab cap).
   * - ``actor.fsdp_config.activation_cpu_offload_pin_memory``
     - Boolean, default ``true``. Back offloaded activations with a reusable
       pinned host slab pool when ``activation_cpu_offload`` is enabled.
   * - ``actor.fsdp_config.activation_cpu_offload_gpu_limit_gb``
     - Float in GiB, default ``0.0``. Offload eligible activations only after
       allocated GPU memory exceeds this threshold (``0.0`` offloads
       immediately).
   * - ``actor.fsdp_config.activation_cpu_offload_pinned_pool_gb``
     - Optional float in GiB, default ``null``. Cap total pinned host memory
       reserved by the activation offload pool. When ``null``, RLinf computes a
       bounded per-rank default (up to 35% of host RAM divided by local ranks,
       capped at 128 GiB and floored at 256 MiB, with a 16 GiB fallback if host
       RAM cannot be queried).
   * - ``actor.fsdp_config.enable_gradient_accumulation``
     - Communicate/update only after the last micro-batch. Speeds up training at
       the cost of GPU memory.
   * - ``actor.fsdp_config.forward_prefetch``
     - FSDP: prefetch the next all-gather during the forward pass (more memory,
       better overlap).
   * - ``actor.fsdp_config.limit_all_gathers``
     - FSDP: limit concurrent all-gathers (recommended when CPU/memory bound).
   * - ``actor.fsdp_config.backward_prefetch``
     - FSDP: prefetch strategy in the backward pass (``null`` / ``pre`` / ``post``).
   * - ``actor.fsdp_config.use_orig_params``
     - FSDP: expose original (unflattened) parameters; better compatibility, more
       communication overhead.
   * - ``actor.fsdp_config.use_liger_kernel``
     - Use Liger kernels (currently Qwen2.5 / Qwen2.5-VL) to cut memory and speed
       up training.
   * - ``actor.fsdp_config.mixed_precision.param_dtype``
     - Parameter dtype.
   * - ``actor.fsdp_config.mixed_precision.reduce_dtype``
     - Reduction dtype.
   * - ``actor.fsdp_config.mixed_precision.buffer_dtype``
     - Buffer dtype.
   * - ``actor.fsdp_config.mixed_precision.fp32_modules``
     - Optional list of dot-delimited ``nn.Module`` path names (default
       ``null``, requires ``strategy: fsdp2``) kept in FP32 with AMP autocast
       disabled and SDPA attention enabled (e.g., ``["model.visual"]`` for VLM
       vision encoders). Unmatched targets or targets with tied weights
       crossing the sharding boundary fail fast at wrap time.
   * - ``actor.fsdp_config.mixed_precision.fp32_modules_tf32``
     - Optional boolean (default ``null``). When explicitly set alongside
       ``fp32_modules``, updates process-wide
       ``torch.backends.cuda.matmul.allow_tf32`` and
       ``torch.backends.cudnn.allow_tf32`` (``true`` keeps fast TF32 matmuls on
       FP32 modules; ``false`` enforces strict IEEE FP32; ``null`` leaves
       PyTorch's process defaults unchanged).
   * - ``actor.fsdp_config.mixed_precision.fp32_residual``
     - Boolean, default ``false`` (requires ``strategy: fsdp2``). Keeps the
       text backbone's residual stream in FP32 while running linear projections
       in ``param_dtype`` (e.g., BF16), scoping ``cast_forward_inputs=False``
       to ``text_backbone`` FSDP2 units so non-text towers such as BF16 VLM
       vision blocks continue casting inputs normally. Recommended VLM
       precision recipe: ``actor.model.precision: fp32`` (keeps sharded storage
       weights in FP32 so HF VLMs such as Qwen3-VL/Qwen3.5 do not downcast
       ``pixel_values`` via ``visual.dtype``), ``strategy: fsdp2``,
       ``param_dtype: bf16``, ``reduce_dtype: fp32``,
       ``fp32_modules: ["model.visual"]``, ``fp32_modules_tf32: True``,
       ``fp32_residual: True``, ``actor.use_fp32_head: True``, and
       ``rollout.sync_fp32_modules: ["visual", "A_log"]``.
   * - ``actor.fsdp_config.amp_autocast.enabled``
     - Enable automatic mixed-precision (AMP) training.
   * - ``actor.fsdp_config.amp_autocast.precision``
     - Numerical precision used by AMP.
   * - ``actor.fsdp_config.grad_scaler.enabled``
     - Enable the gradient scaler.

reward
---------------

.. code:: yaml

  reward:
    reward_type: math
    reward_scale: 5.0

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Description
   * - ``reward.reward_type``
     - Which reward type to use for training (e.g., ``math``).
   * - ``reward.reward_scale``
     - A correct answer receives ``reward_scale``; an incorrect one receives
       ``-reward_scale``.

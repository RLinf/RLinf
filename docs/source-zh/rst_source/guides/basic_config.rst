基础配置
=========

如需带注释的最小 YAML、Hydra 预设地图及单卡最常调参数，建议先阅读 :doc:`../reference/configuration`。本页提供具身智能与智能体训练共用基础参数的完整逐字段说明；任务专用字段请参见 :doc:`embodiment_config` 与 :doc:`agentic_config`。

.. tip::

   **配置文件位置：** 训练 YAML 位于 ``examples/<任务>/config/``\ （例如 ``examples/embodiment/config/``、``examples/sft/config/`` 与 ``examples/reasoning/config/``），独立评测 YAML 位于 ``evaluations/<benchmark>/``。完整目录速查见 :doc:`../reference/configuration`。

hydra
------

.. code:: yaml

  hydra:
    run:
      dir: .
    output_subdir: null

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``hydra.run.dir``
     - Hydra 运行的工作目录。
   * - ``hydra.output_subdir``
     - 输出子目录（设为 ``null`` 则不创建子目录）。

cluster
---------------

.. code:: yaml

  cluster:
    num_nodes: 1
    component_placement:
      actor,inference,rollout: all

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``cluster.num_nodes``
     - 用于训练的物理节点数量。
   * - ``cluster.component_placement``
     - 各组件（进程）的放置策略。每一行是一个 ``component_names: resource_ranks``
       映射：键是一个或多个组件名称（例如 ``rollout`` 或
       ``rollout,inference,actor``），值是分配给它们的硬件（如 GPU）Rank。

Rank 取值支持以下形式：

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 取值
     - 含义
   * - ``all``
     - 使用集群中的所有 GPU。
   * - ``3``
     - 单个整数：使用 GPU 3。
   * - ``0,2,3``
     - 逗号分隔的列表：使用 GPU 0、2 和 3。
   * - ``0-3``
     - 连字符范围：使用 GPU 0、1、2 和 3。
   * - ``0-3,5,7``
     - 组合形式：使用 GPU 0、1、2、3、5 和 7。

而对于更高级的组件放置用法（例如，异构集群中使用不同型号的 GPU、机器人硬件或仅 CPU 节点）以及代码中的自定义，请参见 :doc:`../concepts/placement`。

runner
---------------

.. code:: yaml

  runner:
    task_type: reasoning
    logger:
      log_path: ${runner.output_dir}/${runner.experiment_name}
      project_name: rlinf
      experiment_name: ${runner.experiment_name}
      logger_backends: ["tensorboard"] # wandb, swanlab

    max_epochs: 5
    max_steps: -1

    val_check_interval: 1
    save_interval: 50

    seq_length: 2048

    resume_dir: null
    experiment_name: grpo-1.5b
    output_dir: ../results

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``runner.task_type``
     - 任务类型标识（``embodied``、``embodied_eval``、``reasoning``、``reasoning_eval``、``coding_online_rl``、``sft`` 或 ``offline``）。
   * - ``runner.logger.log_path``
     - 日志输出的根目录。
   * - ``runner.logger.project_name``
     - 实验跟踪的项目名。
   * - ``runner.logger.experiment_name``
     - 实验名称。
   * - ``runner.logger.logger_backends``
     - 日志后端（``tensorboard``、``wandb``、``swanlab``）。详见 :doc:`logger`。
   * - ``runner.max_epochs``
     - 最大训练 epoch 数。
   * - ``runner.max_steps``
     - 最大全局步数；为 ``-1`` 时，依据 ``runner.max_epochs`` 自动确定。
   * - ``runner.val_check_interval``
     - 验证 rollout 的触发频率（``-1`` 关闭）。
   * - ``runner.save_interval``
     - 保存 checkpoint 的步数间隔。
   * - ``runner.enable_per_step_save``
     - 布尔值，默认 ``false``。在两次定期保存之间的每一步写入临时 checkpoint（仅支持 ``runner.task_type: reasoning``）。
   * - ``runner.max_ckpt_to_keep``
     - 整数或 ``null``。最多保留的完整定期 checkpoint 数量；为 ``null`` 或非正整数时保留全部。
   * - ``runner.resume_dir``
     - 完整的 checkpoint 步数目录路径，或设为 ``auto``\ （支持推理、智能体与 SuperMimic）自动恢复最新完整 checkpoint；留空则从头训练。详见 :doc:`resume`。
   * - ``runner.seq_length``
     - 输入到模型的总序列长度（提示 + 生成）。

algorithm
---------------

.. code:: yaml

  algorithm:
    group_size: 2

    logprob_forward_micro_batch_size: 1

    val_rollout_batch_size_per_gpu: 4

    loss_type: ppo
    loss_agg_func: "token-mean"
    kl_beta: 0.0
    kl_penalty_type: low_var_kl
    ratio_clip_eps: 0.2
    entropy_bonus: 0.0
    calculate_entropy: False
    clip_ratio_c: null

    adv_type: grpo
    normalize_advantages: True
    recompute_logprobs: True
    early_stop_imp_ratio: 5.0
    use_valid_token_scale: False

    sampling_params:
      do_sample: True
      temperature: 1.0
      top_k: 1000000
      top_p: 1.0
      repetition_penalty: 1.0

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``algorithm.group_size``
     - 每个提示采样的响应个数（> 1 时启用组基线）。
   * - ``algorithm.logprob_forward_micro_batch_size``
     - log-prob 前向的微批大小。
   * - ``algorithm.val_rollout_batch_size_per_gpu``
     - 验证阶段每 GPU 的 rollout 微批大小。
   * - ``algorithm.loss_type``
     - 策略损失类型（如 ``ppo``）。
   * - ``algorithm.loss_agg_func``
     - token 损失的聚合方式：``token-mean`` 按整个 minibatch 的有效 token 等权平均（静态批与动态批结果一致），``seq-mean-token-mean`` 按每条序列等权平均。
   * - ``algorithm.kl_beta``
     - 加入到奖励中的 KL 权重。
   * - ``algorithm.kl_penalty_type``
     - KL 形态（``kl``、``abs``、``mse``、``low_var_kl`` 或 ``full``）。
   * - ``algorithm.ratio_clip_eps``
     - PPO 比率裁剪阈值。
   * - ``algorithm.entropy_bonus``
     - 熵奖励系数。
   * - ``algorithm.calculate_entropy``
     - 是否计算/记录熵项。
   * - ``algorithm.clip_ratio_c``
     - PPO 的 dual-clip 边界常数（``null`` 或省略表示禁用；设为大于 ``1.0`` 的有限数值即可启用）。
   * - ``algorithm.adv_type``
     - 优势函数估计类型（如 ``grpo``）。
   * - ``algorithm.normalize_advantages``
     - 是否对优势归一化。
   * - ``algorithm.recompute_logprobs``
     - 是否在 actor 侧为采样序列重新计算对数概率。
   * - ``algorithm.early_stop_imp_ratio``
     - 当重要性比超出阈值时提前终止本次更新。
   * - ``algorithm.use_valid_token_scale``
     - 在流式 pipeline 模式下按有效 token 预算缩放微批损失，或在多智能体开启 ``actor.pack_traj`` 拼接多轮轨迹时改用均匀 token 权重。仅推理与 Agent 任务的 Megatron / FSDP 支持，需配合 ``token-mean`` 且 ``algorithm.loss_scales`` 为空，详见 :doc:`agentic_config`。
   * - ``algorithm.sampling_params.do_sample``
     - False 时使用贪心解码。
   * - ``algorithm.sampling_params.temperature``
     - 采样温度。
   * - ``algorithm.sampling_params.top_k``
     - top-k 截断（设很大值等于禁用）。
   * - ``algorithm.sampling_params.top_p``
     - nucleus 采样阈值。
   * - ``algorithm.sampling_params.repetition_penalty``
     - 重复惩罚系数。

rollout
---------------

.. code:: yaml

  rollout:
    group_name: "RolloutGroup"

    gpu_memory_utilization: 0.55

    model:
      model_path: ../../model/DeepSeek-R1-Distill-Qwen-1.5B/
      model_type: qwen2.5

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``rollout.group_name``
     - rollout / inference worker 的逻辑分组名。
   * - ``rollout.gpu_memory_utilization``
     - 目标 GPU 显存占用比例。
   * - ``rollout.model.model_path``
     - 生成后端所用 HF 模型路径。
   * - ``rollout.model.model_type``
     - 后端内部使用的模型架构标记（如 ``qwen2.5``）。

actor
---------------

.. code:: yaml

  actor:
    group_name: "ActorGroup"

    model:
      megatron_checkpoint: null

    seed: 1234

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``actor.group_name``
     - 训练（actor）worker 的逻辑分组名。
   * - ``actor.model.megatron_checkpoint``
     - 训练前加载的模型 Megatron checkpoint 路径。
   * - ``actor.seed``
     - 全局随机种子，便于复现。

reward
---------------

.. code:: yaml

  reward:
    use_reward_model: false

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``reward.use_reward_model``
     - 是否使用奖励模型。

critic
---------------

.. code:: yaml

  critic:
    use_critic_model: false

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``critic.use_critic_model``
     - 是否使用价值网络（critic）。

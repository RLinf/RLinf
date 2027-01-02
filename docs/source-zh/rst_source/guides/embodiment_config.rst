具身配置
========

如需带注释的最小具身 YAML 与 Hydra 预设地图，请先阅读 :doc:`../reference/configuration`。本页给出具身智能 RL 训练专用参数的完整说明，扩展自 :doc:`basic_config`。

defaults
---------------

.. code:: yaml

  defaults:
    - base/embodied_rl
    - env/maniskill_put_on_plate_in_scene_25_main@env.train
    - env/maniskill_ood_template@env.eval
    - model/openvla_oft@actor.model
    - algorithm/ppo@algorithm
    - _self_

``defaults``：Hydra 配置继承。``base/embodied_rl`` 默认引入 ``cluster/collocated``、``runner``、``hybrid_engines/fsdp`` 与 ``weight_syncer/patch_syncer`` 预设；``<group>@<target>`` 语法把预设挂载到对应配置节点（例如 ``model/openvla_oft@actor.model`` 填充 ``actor.model``）。

hydra
---------------

.. code:: yaml

  hydra:
    searchpath:
      - file://${oc.env:EMBODIED_PATH}/config/

``hydra.searchpath``：配置文件的额外搜索路径。``EMBODIED_PATH`` 指向具身示例的配置目录。

runner
---------------

.. code:: yaml

  runner:
    only_eval: False
    overlap_env_bootstrap: False
    enable_decoupled_mode: False

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``runner.only_eval``
     - 仅运行评估，不进行训练。
   * - ``runner.overlap_env_bootstrap``
     - 让环境引导（重置）与 Actor 训练重叠，以隐藏重置延迟。当环境重置较慢时尤为有用。仅当 ``env.train.enable_offload`` 为 False 时生效；环境与 Actor 共用同一加速器时，开启此选项可能增加显存压力。
   * - ``runner.enable_decoupled_mode``
     - 将 Env Worker 与 Rollout Worker 解耦。开启后，Env Worker 不再绑定到固定的
       Rollout Worker rank：Env Worker 将观测推送到共享 Channel，空闲的 Rollout
       Worker 动态拉取批次。当 Env 步进耗时波动较大（长尾延迟）或 Env Worker 多于
       Rollout Worker 时有帮助。要求 ``env_world_size >= rollout_world_size``，且与
       ``enable_p2p`` 不兼容。详见 :doc:`env_decoupled_mode`。

诸如 ``runner.task_type``\ （设为 ``embodied``）、``runner.max_epochs``、
``runner.save_interval``、``runner.val_check_interval`` 与 ``runner.resume_dir``
等共享键在 :doc:`basic_config` 中说明。

algorithm
---------------

.. code:: yaml

  algorithm:
    normalize_advantages: True
    kl_penalty: kl

    reward_type: chunk_level
    logprob_type: token_level
    entropy_type: token_level

    adv_type: gae
    loss_type: actor_critic
    loss_agg_func: "token-mean"

    bootstrap_type: always
    kl_beta: 0.0
    entropy_bonus: 0.0
    clip_ratio_low: 0.2
    clip_ratio_high: 0.28
    clip_ratio_c: null
    value_clip: 0.2
    huber_delta: 10.0

    gamma: 0.99
    gae_lambda: 0.95

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``algorithm.normalize_advantages``
     - 在批次内对优势进行归一化。
   * - ``algorithm.kl_penalty``
     - KL 散度估计方式（``kl``、``abs``、``mse``、``low_var_kl`` 或 ``full``）。
   * - ``algorithm.reward_type``
     - 奖励聚合粒度（``chunk_level`` 或 ``action_level``）。默认同时驱动
       ``actor.model.value_type``。
   * - ``algorithm.logprob_type``
     - 对数概率计算粒度（例如 ``token_level``）。
   * - ``algorithm.entropy_type``
     - 熵计算粒度（例如 ``token_level``）。
   * - ``algorithm.adv_type``
     - 优势估计器（例如 PPO 使用 ``gae``）。
   * - ``algorithm.loss_type``
     - 策略损失类型。``actor_critic`` 启用带价值头的 PPO（要求
       ``actor.model.add_value_head: True``）。
   * - ``algorithm.loss_agg_func``
     - token 损失的聚合方式（例如 ``token-mean``）。
   * - ``algorithm.bootstrap_type``
     - 在 episode 边界如何对 Q 值进行自举：``standard`` 仅在截断时自举；``always`` 在
       截断或终止时都自举。
   * - ``algorithm.kl_beta``
     - 加入奖励的 KL 惩罚权重。
   * - ``algorithm.desired_kl``
     - 同步具身 FSDP PPO 在关闭训练流水线时可指定解析 KL 目标值。将 ``actor.optim.lr_scheduler`` 设为 ``torch_constant``，使调整后的学习率在后续迭代生效。策略需以 ``kl_divergence`` 返回每个样本从旧策略到当前策略的 KL。每次优化前，worker 计算全局批次均值。均值超过目标的两倍，学习率除以 1.5，下限为 1e-5。均值为正且低于目标的一半，学习率乘以 1.5，上限为 1e-2。
   * - ``algorithm.entropy_bonus``
     - 熵奖励系数。
   * - ``algorithm.clip_ratio_low`` / ``clip_ratio_high``
     - 重要性比值的 PPO 上/下裁剪界（非对称裁剪）。
   * - ``algorithm.clip_ratio_c``
     - PPO 的 dual-clip 边界常数（``null`` 或省略表示禁用；设为大于 ``1.0`` 的有限数值，如 ``3.0``，即可启用）。
   * - ``algorithm.kl_clip_target``
     - 同步 FSDP OpenPI PPO/GRPO 中按动作块条件 KL 收紧概率比 clip 范围的目标值（``null`` 或省略表示禁用；命令行需加 ``+``，如 ``+algorithm.kl_clip_target=0.05``）。详见 :ref:`按 KL 收紧概率比的 clip 范围 <kl-adaptive-clip-bounds>`。
   * - ``algorithm.value_clip``
     - 价值函数裁剪阈值（PPO 价值损失）。
   * - ``algorithm.huber_delta``
     - 价值损失使用的 Huber 损失 delta。
   * - ``algorithm.gamma``
     - 折扣因子。
   * - ``algorithm.gae_lambda``
     - GAE 平滑因子。
   * - ``algorithm.max_recompute_logprob_gap``
     - 开启 ``algorithm.recompute_logprobs`` 时，若某个样本的总 log-probability 在 rollout 与 actor 之间的差值超过该值，则停止训练。``null``\ （默认）只把最大差值记录为 ``actor/rollout_train_joint_logprob_gap_max``。OpenPI 减小跨 batch size 差异的配置见 :ref:`用 Batch-Invariant 算子对齐 rollout 与 actor 的 log-prob <openpi-batch-invariant>`。

``algorithm.group_size``\ （每个 prompt 的回复数；GRPO 始终 > 1）为共享键，在
:doc:`basic_config` 中说明。

用 KL 早停控制 Actor 更新幅度
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

同一个 rollout batch 反复用于更新时，policy 可能在一轮内变化过大。Actor 在第一次 optimizer step 前记录一组固定 action chunk 的去噪转移分布，之后每一步都在同一组转移上比较当前分布和最初记录的分布，计算平均条件 KL。KL 达到目标后结束本轮更新，触发早停的这一步仍然生效。

KL 早停仅适用于同步 FSDP 的 OpenPI PPO 或 GRPO 训练（OpenPI 配置见 :doc:`../examples/embodied/pi0`），配置需满足以下条件：

- 奖励和 log-prob 均按 action chunk 计算：``algorithm.reward_type: chunk_level``、``algorithm.logprob_type: chunk_level``。
- OpenPI 使用噪声强度大于 0 的 Flow-SDE：``actor.model.openpi.noise_method: flow_sde``、``actor.model.openpi.noise_level > 0``。
- 关闭 joint log-prob 与 NFT 模式：``actor.model.openpi.joint_logprob: false``、``actor.model.openpi.is_nft: false``。

在符合条件的训练配置（例如 ``examples/embodiment/config/libero_object_ppo_openpi.yaml``）中加入以下内容：

.. code:: yaml

  algorithm:
    kl_stop:
      enabled: true
      target_kl: 0.05

也可以通过 Hydra 命令行追加（基础配置中未定义 ``algorithm.kl_stop`` 时，键名前需加 ``+``）：

.. code:: bash

  +algorithm.kl_stop.enabled=true +algorithm.kl_stop.target_kl=0.05

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``algorithm.kl_stop.enabled``
     - 是否在每个 rollout batch 的多轮更新中启用 KL 早停。默认关闭（``false``）；启用后若没有有效 action chunk 可供测量，仍按配置执行全部更新。
   * - ``algorithm.kl_stop.target_kl``
     - 触发早停的条件 KL 目标，启用时设为有限正数。
   * - ``algorithm.kl_stop.cache_prefix``
     - 复用冻结 VLM 的 prefix attention KV cache，以额外显存换取更少的 prefix 重复计算。要求配置 ``actor.model.openpi.train_expert_only: true`` 且 VLM 未使用 dropout，否则启动时会抛出 ``ValueError``。默认关闭（``false``）。

启用后，actor 会在 ``train/actor/kl_stop/`` 下记录早停指标（完整列表见 :doc:`../reference/metrics`）：

- ``train/actor/kl_stop/first_kl`` 与 ``train/actor/kl_stop/last_kl``：本轮第一次和最后一次 optimizer step 后的平均条件 KL。
- ``train/actor/kl_stop/used_frac`` 与 ``train/actor/kl_stop/steps_used``：实际执行的 optimizer step 比例和步数。


env
---------------

.. code:: yaml

  env:
    group_name: "EnvGroup"

    train:
      enable_offload: True
      rollout_epoch: 1
      total_num_envs: 128
      auto_reset: True
      ignore_terminations: False
      use_fixed_reset_state_ids: False
      max_episode_steps: 80
      max_steps_per_rollout_epoch: 160

    eval:
      enable_offload: True
      rollout_epoch: 1
      total_num_envs: 16
      auto_reset: True
      ignore_terminations: True
      use_fixed_reset_state_ids: True
      max_episode_steps: 80
      max_steps_per_rollout_epoch: 80

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``env.group_name``
     - 环境 Worker 组的逻辑名称。
   * - ``env.train.enable_offload`` / ``env.eval.enable_offload``
     - 卸载训练/评估环境以降低显存占用。
   * - ``env.train.rollout_epoch`` / ``env.eval.rollout_epoch``
     - 每个训练/评估步的 rollout 轮数。评估指标会在相同种子的多次遍历上取平均。
   * - ``env.train.total_num_envs`` / ``env.eval.total_num_envs``
     - 训练/评估的并行环境总数。
   * - ``env.train.auto_reset`` / ``env.eval.auto_reset``
     - episode 终止时自动重置环境。
   * - ``env.train.ignore_terminations`` / ``env.eval.ignore_terminations``
     - 忽略 episode 终止；开启后 episode 仅在 ``max_episode_steps`` 处结束。
   * - ``env.train.use_fixed_reset_state_ids`` / ``env.eval.use_fixed_reset_state_ids``
     - 使用固定的重置状态 ID（False 表示随机化）。GRPO 始终为 True；PPO 默认 False。
   * - ``env.train.max_episode_steps`` / ``env.eval.max_episode_steps``
     - 每个 episode 的最大步数（截断范围）。
   * - ``env.train.max_steps_per_rollout_epoch`` / ``env.eval.max_steps_per_rollout_epoch``
     - 每个 rollout 轮采集的最大环境步数。必须能被 ``actor.model.num_action_chunks``
       整除。
   * - ``env.train.envs`` / ``env.eval.envs``
     - 以名字为 key 的多份环境配置，设置后 ``env.train`` 或 ``env.eval`` 成为异构的，每份环境配置运行在自己的一段 env worker 上。见 :doc:`hetero_envs` 。
   * - ``env.train.policy_obs`` / ``env.eval.policy_obs``
     - 发送给 policy 的观测 key 和图像尺寸，用来统一相机配置不同的环境格式，使它们在 actor 训练阶段共用同一个训练池，并在路由到同一 rollout worker 且 ``unnorm_key`` 等 policy 参数也相同时能够共享 rollout 前向计算。见 :doc:`hetero_envs` 。
   * - ``env.train.envs.<name>.unnorm_key`` / ``env.eval.envs.<name>.unnorm_key``
     - OpenVLA-OFT 还原这份环境配置的动作时使用的统计量，用来代替 ``actor.model.unnorm_key`` 。见 :doc:`hetero_envs` 。

rollout
---------------

.. code:: yaml

  rollout:
    sampling_params:
      do_sample: True
      temperature_train: 1.0
      temperature_eval: 0.6
      top_k: 0
      top_p: 1.0
      repetition_penalty: 1.0

    group_name: "RolloutGroup"
    rollout_backend: "huggingface"
    enable_offload: True
    pipeline_stage_num: 1
    rollout_queue_size: 0
    match_actor_precision: False

    model:
      model_path: "/path/to/hf_model"
      precision: ${actor.model.precision}

**sampling_params（自回归 VLA 策略）：** 连续策略（MLP、CNN、OpenPI、GR00T 等）不使用
``rollout.sampling_params``。

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``rollout.sampling_params.do_sample``
     - 为 False 时使用确定性解码。
   * - ``rollout.sampling_params.temperature_train`` / ``temperature_eval``
     - 训练与评估时的采样温度。
   * - ``rollout.sampling_params.top_k`` / ``top_p``
     - top-k 与核采样参数。
   * - ``rollout.sampling_params.repetition_penalty``
     - 对重复 token 的惩罚。
   * - ``rollout.seed``
     - Hugging Face rollout 后端可选的训练种子。每个采样 worker 在加载策略前，将自身的 rank 加到该种子上。
   * - ``rollout.group_name``
     - Rollout Worker 组的逻辑名称。
   * - ``rollout.rollout_backend``
     - 模型后端（例如 ``huggingface``）。
   * - ``rollout.enable_offload``
     - 卸载 rollout 模型以降低显存占用。
   * - ``rollout.pipeline_stage_num``
     - rollout 的流水线阶段数。
   * - ``rollout.rollout_queue_size``
     - 仅当 ``runner.enable_decoupled_mode`` 为 True 时使用。限制单个 Rollout Worker
       一次聚合多少个 Env 分片。``0`` 使用默认值
       ``ceil(env_world_size // rollout_world_size)``；更小的值减少等待时间，更大的值
       提升推理批利用率。详见 :doc:`env_decoupled_mode`。
   * - ``rollout.match_actor_precision``
     - 将 OpenPI actor 的 FSDP1 混合精度配置镜像到未分片的 Hugging Face rollout 模型，让 rollout 和 actor 训练的计算精度一致（仅训练阶段支持，默认 ``False``）。前置条件和 OpenPI 配置示例见 :ref:`对齐 rollout 与 actor 的 FSDP 混合精度 <openpi-rollout-precision>`。
   * - ``rollout.model.model_path``
     - rollout 使用的模型检查点路径（可与 Actor 相同）。
   * - ``rollout.model.precision``
     - rollout 的推理精度。

actor
---------------

.. code:: yaml

  actor:
    group_name: "ActorGroup"
    training_backend: "fsdp"
    micro_batch_size: 40
    global_batch_size: 640
    seed: 1234
    enable_offload: True

    model:
      model_path: "/path/to/huggingface_model"
      model_type: "openvla_oft"
      implement_version: "rlinf"
      action_dim: 7
      num_action_chunks: 8
      use_proprio: False
      use_film: False
      unnorm_key: bridge_orig
      value_type: ${algorithm.reward_type}
      add_value_head: True
      center_crop: True
      do_sample: False
      max_prompt_length: 30

      precision: "bf16"
      vocab_size: 32000
      hidden_size: 4096
      policy_setup: "widowx_bridge"
      image_size: [224, 224]
      is_lora: True
      lora_rank: 32
      lora_path: /path/to/models/oft-sft/lora_004000/
      num_images_in_input: 1
      attn_implementation: "flash_attention_2"
      low_cpu_mem_usage: True
      trust_remote_code: True

    optim:
      lr: 1.0e-4
      value_lr: 3.0e-3
      adam_beta1: 0.9
      adam_beta2: 0.999
      adam_eps: 1.0e-08
      weight_decay: 0.01
      clip_grad: 10.0
      critic_warmup_steps: 0

**顶层**

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``actor.group_name``
     - Actor Worker 组的逻辑名称。
   * - ``actor.training_backend``
     - 训练后端（具身 VLA 训练使用 ``fsdp``）。
   * - ``actor.micro_batch_size``
     - 每个 GPU 的微批大小。
   * - ``actor.global_batch_size``
     - 所有 GPU 上的全局批大小。
   * - ``actor.seed``
     - 用于可复现性的全局随机种子。
   * - ``actor.enable_offload``
     - 卸载 Actor 模型以降低内存占用。

**模型配置**

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``actor.model.model_type``
     - 模型架构名称（例如 ``openvla_oft``）。
   * - ``actor.model.model_path``
     - HuggingFace 模型路径。
   * - ``actor.model.implement_version``
     - OpenVLA-OFT 的实现变体：``rlinf``\ （RLinf 发布的 LIBERO / ManiSkill 模型）或
       ``official``\ （RoboTwin / 上游 OpenVLA-OFT，支持 ``use_film`` 与 ``use_proprio``）。
   * - ``actor.model.action_dim``
     - 动作空间维度。
   * - ``actor.model.num_action_chunks``
     - 环境实际执行的动作块长度。对 OpenPI（``openpi``）而言，这 **不是** 网络 horizon：后者优先用 ``openpi.action_horizon``，否则用 ``openpi.config_name`` 对应官方 OpenPI ``TrainConfig.model.action_horizon``。参见 :doc:`../examples/embodied/pi0`。
   * - ``actor.model.openpi.batch_invariant_ops``
     - 为 OpenPI 的图像 patch 投影、线性层、FFN、RMSNorm 方差归约、注意力与 RL head 启用 batch-invariant 算子，以减小不同 batch size 下的 log-prob 差异。默认为 ``False``，需要 NVIDIA Ampere（SM80+）及以上 GPU、PyTorch 2.6+ 与 Triton。参见 :ref:`用 Batch-Invariant 算子对齐 rollout 与 actor 的 log-prob <openpi-batch-invariant>`。
   * - ``actor.model.use_proprio``
     - 是否向模型输入本体感受状态。
   * - ``actor.model.use_film``
     - 使用 FiLM 语言条件（仅 ``official`` OpenVLA-OFT）。
   * - ``actor.model.unnorm_key``
     - 动作反归一化统计量的键。
   * - ``actor.model.value_type``
     - 价值头粒度；继承自 ``algorithm.reward_type``。
   * - ``actor.model.add_value_head``
     - 添加价值头。当 ``algorithm.loss_type`` 为 ``actor_critic`` 时必须为 True。
   * - ``actor.model.center_crop``
     - 是否对输入图像进行中心裁剪。
   * - ``actor.model.do_sample``
     - 动作生成时是否采样（而非贪心）。
   * - ``actor.model.max_prompt_length``
     - 输入 VLA 主干的最大 prompt 长度（token）。
   * - ``actor.model.precision``
     - 数值精度（``bf16``、``fp16``、``fp32``）。
   * - ``actor.model.vocab_size``
     - 词表大小。
   * - ``actor.model.hidden_size``
     - 隐藏层维度。
   * - ``actor.model.policy_setup``
     - 策略/本体设定（例如 ``widowx_bridge``）。
   * - ``actor.model.image_size``
     - 输入图像尺寸 ``[height, width]``。
   * - ``actor.model.is_lora``
     - 是否使用 LoRA 微调。
   * - ``actor.model.lora_rank``
     - LoRA 低秩适配的秩。
   * - ``actor.model.lora_path``
     - LoRA 权重路径。
   * - ``actor.model.merged_loras``
     - 加载时合并进基础权重的 LoRA adapter 列表，每项为 ``{path, scale}`` ， ``scale`` 是合并的 adapter 更新量所占的比例。可训练的 LoRA（ ``is_lora`` ）加在合并后的权重之上。
   * - ``actor.model.num_images_in_input``
     - 模型输入中的图像数量。
   * - ``actor.model.attn_implementation``
     - 注意力实现（例如 ``flash_attention_2``）。
   * - ``actor.model.low_cpu_mem_usage``
     - 使用低 CPU 内存初始化。
   * - ``actor.model.trust_remote_code``
     - 加载模型时信任远程代码。

.. note::

   OpenVLA（基础版）架构在 ``actor.model`` 下还额外提供 ``add_bias_linear`` 与
   ``add_qkv_bias``；OpenVLA-OFT 不使用它们。

**优化器配置**

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``actor.optim.lr``
     - 策略网络的学习率。
   * - ``actor.optim.value_lr``
     - 价值头的学习率。
   * - ``actor.optim.adam_beta1`` / ``adam_beta2`` / ``adam_eps``
     - Adam 优化器超参数。
   * - ``actor.optim.weight_decay``
     - L2 权重衰减。
   * - ``actor.optim.clip_grad``
     - 梯度裁剪范数。
   * - ``actor.optim.critic_warmup_steps``
     - 在更新策略前，仅训练价值头的步数（0 表示禁用预热）。

分词器（``actor.tokenizer.*``）与 FSDP（``actor.fsdp_config.*``）子节遵循
:doc:`agentic_config` 与 :doc:`basic_config` 中的共享 schema；FSDP 预设从
``hybrid_engines/fsdp`` 挂载。

环境专用配置
------------------------------------

以下参数位于环境预设中（通过 ``defaults`` 挂载），以 LIBERO-10 为例。

**环境类型**

.. code:: yaml

  env_type: libero
  task_suite_name: libero_10

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``env_type``
     - 模拟器类型（``libero`` 表示 LIBERO 基准）。
   * - ``task_suite_name``
     - 任务套件（``libero_10`` 表示 10 任务基准）。

**奖励配置**

.. code:: yaml

  use_rel_reward: true
  reward_coef: 5.0

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``use_rel_reward``
     - 使用相对奖励（当前步与上一步奖励之差）。
   * - ``reward_coef``
     - 用于缩放奖励的系数。

**随机化与分组**

.. code:: yaml

  seed: 0
  group_size: 1
  use_fixed_reset_state_ids: True

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``seed``
     - 环境初始化的随机种子。
   * - ``group_size``
     - 每组的环境数量；继承自 ``algorithm.group_size``。
   * - ``use_fixed_reset_state_ids``
     - 使用固定的重置状态 ID（False 表示随机化）。GRPO 始终为 True；PPO 默认 False。

**视频录制**

.. code:: yaml

  video_cfg:
    save_video: true
    info_on_video: true
    video_base_dir: ${runner.logger.log_path}/video/train

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``video_cfg.save_video``
     - 启用视频录制。
   * - ``video_cfg.info_on_video``
     - 在视频上叠加训练信息。
   * - ``video_cfg.video_base_dir``
     - 视频保存目录。

**相机配置**

.. code:: yaml

  init_params:
    camera_heights: 256
    camera_widths: 256

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``init_params.camera_heights``
     - 相机图像高度（像素）。
   * - ``init_params.camera_widths``
     - 相机图像宽度（像素）。


Cluster MPS 配置
----------------

通过 ``cluster.mps`` 让指定的 worker 组连接已有的单节点 NVIDIA MPS 服务。启动示例和调优方法见 :doc:`MPS GPU 共享与自动调优 <mps_tuning>`。

.. code-block:: yaml

   cluster:
     num_nodes: 1
     mps:
       pipe_directory: /tmp/rlinf-mps-1000/default
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 参数
     - 说明
   * - ``pipe_directory``
     - 填写正在运行的 MPS 服务所用管道目录的绝对路径。
   * - ``worker_groups``
     - 按组名为每个进程设置活跃线程百分比上限，取值为 1 至 100。只列出组名或将某组的值设为 ``null`` 时，对应的进程使用 100% 上限。
   * - ``enabled``
     - 可选。填好管道路径和组名后默认启用。设为 ``false`` 或省略整个 ``cluster.mps`` 时，RLinf 不注入 MPS 环境变量。

新增算法
========

无需修改 RLinf 的 runner 或 worker，即可注册自定义 Advantage 函数、Policy Loss 函数或 Loss 聚合函数。注册完成后，可在配置中用 ``algorithm.adv_type`` 选用 Advantage、用 ``algorithm.loss_type`` 选用 Policy Loss；LLM 与 agent 配置还可用 ``algorithm.loss_agg_func`` 选用聚合函数。

扩展点速览
----------

.. list-table::
   :header-rows: 1
   :widths: 24 28 22 26

   * - 扩展组件
     - 注册方式
     - 配置字段
     - 参考源码
   * - Advantage 函数
     - ``@register_advantage(name)``
     - ``algorithm.adv_type``
     - ``rlinf/algorithms/advantages.py``
   * - Policy Loss 函数
     - ``@register_policy_loss(name)``
     - ``algorithm.loss_type``
     - ``rlinf/algorithms/losses.py``
   * - Loss 聚合函数
     - ``@register_loss_agg(name)``
     - ``algorithm.loss_agg_func``
     - ``rlinf/algorithms/registry.py``

三类注册表均按进程独立维护：主仓内新增组件在模块导入时自动注册；外部仓库通过 ``RLINF_EXT_MODULE`` 完成注册（见 :ref:`out-of-tree-extensions`\ ）。自定义 Reward 请见 :doc:`基于规则的 Reward <rule_reward>` 与 :doc:`基于模型的 Reward <reward_model>`。

1. 自定义 Advantage 函数
------------------------

在 ``rlinf/algorithms/advantages.py``\ （或外部扩展模块）中编写带 ``@register_advantage(name)`` 装饰器的函数。函数签名需保留 ``**kwargs`` 以接收公共 batch 字段，并返回 ``(advantages, returns)`` 二元组（无 critic 的算法可将 ``returns`` 设为 ``None``）。

.. code-block:: python

   import torch

   from rlinf.algorithms.registry import register_advantage


   @register_advantage("centered_reward")
   def compute_centered_advantages(
       rewards: torch.Tensor,
       loss_mask: torch.Tensor,
       normalize_advantages: bool = True,
       **kwargs,
   ) -> tuple[torch.Tensor, None]:
       scores = rewards.reshape(-1) if rewards.ndim == 2 else rewards
       advantages = scores.unsqueeze(0).expand_as(loss_mask) * loss_mask
       if normalize_advantages:
           valid = advantages[loss_mask.bool()]
           if valid.numel() > 0:
               advantages = (advantages - valid.mean()) / (valid.std() + 1e-5)
       return advantages, None

调用链路说明：

- ``@register_advantage("centered_reward")`` 按小写名称注册函数及其 ``AdvantageSpec`` 元数据；需要组内基线时可传入 ``requires_group_baseline=True``，在配置校验阶段检查 ``algorithm.group_size > 1``。
- ``calculate_adv_and_returns(adv_type="centered_reward", task_type=..., ...)`` 调度到已注册的函数，具身任务直接分发到任意已注册的 ``adv_type``。
- 单轮推理任务默认向自定义函数传入一维 ``rewards``\ （形状 [bsz]）、``loss_mask``\ （形状 [seq_len, bsz]）、``group_size`` 和 ``algorithm_cfg``，无需自定义 actor 封装。
- 带 ``dynamic=True`` 注册的多轮动态算法直接处理变长 ``TokenRows``。

在 YAML 或命令行中启用：

.. code-block:: yaml

   algorithm:
     adv_type: centered_reward
     normalize_advantages: True

在本地 CPU 上直接验证（无需启动 Ray）：

.. code-block:: bash

   python -c '
   import torch
   import rlinf.algorithms.advantages  # 触发主仓内置注册
   from rlinf.algorithms.registry import calculate_adv_and_returns

   out = calculate_adv_and_returns(
       adv_type="raw",
       task_type="embodied",
       reward_type="chunk_level",
       logprob_type="chunk_level",
       rewards=torch.tensor([[[1.0], [0.0]], [[0.5], [0.0]]]),
       dones=torch.zeros(3, 2, 1, dtype=torch.bool),
       loss_mask=torch.ones(2, 2, 1, dtype=torch.bool),
       group_size=2,
   )
   print("advantages shape:", out["advantages"].shape)
   '

多轮动态 Advantage
~~~~~~~~~~~~~~~~~~

多轮 Agent 训练使用变长 ``TokenRows`` batch（``agentloop.is_dynamic_rollout_batch: True``）。在 ``@register_advantage`` 上声明元数据标志，配置校验和调度就会自动识别并路由：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 标志参数
     - 含义
   * - ``dynamic=True``
     - 接收并返回变长 ``TokenRows``\ （一维张量列表），替代稠密二维张量。
   * - ``requires_critic=True``
     - 标记运行在 critic 路径并读取 ``values`` 的算法，校验时与 ``critic.use_critic_model`` 匹配。
   * - ``requires_group_baseline=True``
     - 配置校验阶段强制要求 ``algorithm.group_size > 1``。

FSDP 与 Megatron 多 Agent worker 会把同一套 batch 字段与配置传入动态 Advantage 函数：

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 参数
     - 内容
   * - ``extra_fields``
     - 来自 ``DynamicRolloutResult.extra_fields_train`` 的每轮训练元数据字典，保留原键名。
   * - ``prompt_lengths``
     - 每轮 prompt token 长度的一维张量，用于恢复单条轨迹内各轮的时间顺序。
   * - ``is_end``
     - 标记各轮是否为轨迹终止步的一维布尔张量。
   * - ``gamma``
     - 来自 ``algorithm.gamma`` 的折扣因子（默认 ``1.0``）。
   * - ``algorithm_cfg``
     - 完整的 ``algorithm`` 配置字典，便于读取自定义 YAML 超参数。

下面示例将每轮 Reward 与 ``DynamicRolloutResult.extra_fields_train["step_signal"]`` 中的步级信号结合，计算 Advantage：

.. code-block:: python

   from collections.abc import Mapping
   from typing import Any

   import torch

   from rlinf.algorithms.registry import register_advantage


   @register_advantage("step_weighted", dynamic=True)
   def compute_step_weighted_advantages(
       rewards: torch.Tensor,
       loss_mask: list[torch.Tensor],
       extra_fields: dict[str, torch.Tensor],
       algorithm_cfg: Mapping[str, Any],
       **kwargs,
   ) -> tuple[list[torch.Tensor], None]:
       weight = algorithm_cfg.get("step_advantage_w", 0.5)
       step_signal = extra_fields["step_signal"].to(rewards.dtype)
       advantages = [
           mask.to(rewards.dtype) * (reward + weight * signal)
           for mask, reward, signal in zip(loss_mask, rewards, step_signal)
       ]
       return advantages, None

2. 自定义 Policy Loss 函数
--------------------------

在 ``rlinf/algorithms/losses.py``\ （或外部扩展模块）中编写带 ``@register_policy_loss(name)`` 装饰器的函数。保留 ``**kwargs``，对 FP32 精度做断言以保证数值稳定，并返回 ``(loss, metrics_dict)``，其中 loss 为标量张量，每项指标必须为位于 ``loss.device`` 上的已 detach 标量张量（具身任务也接受 Python 浮点数）。

.. code-block:: python

   from typing import Callable, Optional

   import torch

   from rlinf.algorithms.registry import register_policy_loss
   from rlinf.utils.utils import masked_mean


   @register_policy_loss("clipped_pg")
   def compute_clipped_pg_loss(
       logprobs: torch.Tensor,
       old_logprobs: torch.Tensor,
       advantages: torch.Tensor,
       clip_ratio_low: float = 0.2,
       clip_ratio_high: float = 0.2,
       loss_mask: Optional[torch.Tensor] = None,
       loss_agg_func: Optional[Callable[..., torch.Tensor]] = masked_mean,
       **kwargs,
   ) -> tuple[torch.Tensor, dict]:
       assert logprobs.dtype == torch.float32
       assert old_logprobs.dtype == torch.float32
       assert advantages.dtype == torch.float32

       if loss_mask is None:
           loss_mask = torch.ones_like(logprobs, dtype=torch.bool)

       ratio = torch.where(loss_mask, torch.exp(logprobs - old_logprobs), 0.0)
       clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
       pg_loss = torch.maximum(-advantages * ratio, -advantages * clipped_ratio)
       loss = loss_agg_func(pg_loss, loss_mask)
       metrics = {
           "actor/policy_loss": loss.detach(),
           "actor/ratio": masked_mean(ratio, loss_mask).detach(),
       }
       return loss, metrics

调用链路说明：

- ``@register_policy_loss("clipped_pg")`` 按小写名称将 Loss 函数写入 ``LOSS_REGISTRY``。
- 给 ``@register_policy_loss`` 传入 ``requires_value_head=True`` 会在配置校验时要求开启 value head；传入 ``supports_importance_sampling_fix=True`` 表示自定义 Loss 会自行消费透传参数完成重要性采样修正。
- ``policy_loss(loss_type="clipped_pg", task_type=..., ...)`` 会预处理具身任务输入、调用自定义 Loss 函数并整理日志指标。
- actor worker 会传入 ``algorithm_cfg``，自定义 Loss 可直接读取专属 YAML 参数，无需继承改写 worker。
- LLM 与 agent actor 还会透传可选的 ``ref_logprobs``、\ ``rollout_logprobs`` 以及重要性采样开关与裁剪上限（``importance_sampling_fix`` 与 ``importance_sampling_clip``），方便读取 behavior policy 或 reference policy 的 log-prob。
- Megatron actor 仅在设置了 ``algorithm.early_stop_imp_ratio`` 时读取 ``metrics["actor/ratio"]``；不计算 ratio 的 Loss 将 ``algorithm.early_stop_imp_ratio`` 设为 ``null``，就能省略这项指标。

在 YAML 或命令行中启用：

.. code-block:: yaml

   algorithm:
     loss_type: clipped_pg
     clip_ratio_low: 0.2
     clip_ratio_high: 0.2

序列级 Loss
~~~~~~~~~~~

LLM 与 agent actor 会向 ``policy_loss()`` 传入稠密的 ``[batch, seq_len]`` 张量。可直接调用 ``sequence_masked_sum`` 和 ``sequence_masked_mean`` 沿 token 维归约，即使 mask 外含非有限值或整行无有效 token，前向结果与反向梯度均保持安全：

.. code-block:: python

   import torch

   from rlinf.algorithms.registry import register_policy_loss
   from rlinf.utils.utils import masked_mean, sequence_masked_mean


   @register_policy_loss("gspo_example")
   def compute_gspo_example_loss(
       logprobs: torch.Tensor,
       old_logprobs: torch.Tensor,
       advantages: torch.Tensor,
       clip_ratio_low: float = 0.2,
       clip_ratio_high: float = 0.2,
       loss_mask: torch.Tensor | None = None,
       loss_agg_func=masked_mean,
       **kwargs,
   ) -> tuple[torch.Tensor, dict]:
       if loss_mask is None:
           loss_mask = torch.ones_like(logprobs, dtype=torch.bool)
       valid_advantages = torch.where(loss_mask, advantages, 0.0)
       seq_log_ratio = sequence_masked_mean(
           logprobs - old_logprobs, loss_mask, dim=-1, keepdim=True
       )
       seq_ratio = seq_log_ratio.exp()
       clipped_ratio = torch.clamp(seq_ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
       pg_loss = torch.maximum(
           -valid_advantages * seq_ratio, -valid_advantages * clipped_ratio
       )
       loss = loss_agg_func(pg_loss, loss_mask)
       valid_seq = loss_mask.bool().any(dim=-1)
       metrics = {
           "actor/policy_loss": loss.detach(),
           "actor/ratio": masked_mean(seq_ratio.squeeze(-1).detach(), valid_seq),
       }
       return loss, metrics

Loss 聚合函数
~~~~~~~~~~~~~

LLM actor、Agent actor 与 Megatron critic 支持 ``token-mean``、\ ``seq-mean-token-sum``、\ ``seq-mean-token-mean`` 和 ``seq-mean-token-sum-norm`` 四种内置聚合方式（具身任务和同步 SearchR1 PPO 仅支持 ``token-mean``）。

``seq-mean-token-sum-norm`` 用固定常数归一化每条序列的有效 token 之和（默认取 actor 的 response 长度，独立调用时回退为 ``values.shape[-1]``）。可用 ``algorithm.loss_agg_norm_constant`` 覆盖：

.. code-block:: yaml

   algorithm:
     loss_agg_func: seq-mean-token-sum-norm
     loss_agg_norm_constant: 1024

用 ``@register_loss_agg(name)`` 注册签名为 ``(values, mask) -> torch.Tensor`` 的自定义聚合函数。如果要在 worker 初始化时读取 ``algorithm_cfg`` 或 ``default_norm_constant``，传入 ``factory=True`` 并返回同样签名的聚合函数：

.. code-block:: python

   from collections.abc import Mapping
   from typing import Any, Optional

   import torch

   from rlinf.algorithms.registry import register_loss_agg
   from rlinf.utils.utils import masked_mean


   @register_loss_agg("scaled_token_mean", factory=True)
   def build_scaled_token_mean(
       algorithm_cfg: Optional[Mapping[str, Any]] = None,
       default_norm_constant: Optional[float] = None,
   ):
       scale = float(algorithm_cfg.get("loss_agg_scale", 1.0)) if algorithm_cfg else 1.0

       def _agg(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
           return masked_mean(values, mask) * scale

       return _agg

**微批归一化的设计说明**：动态批会把不同条数、不同有效长度的序列打进各个微批，而 Megatron 和 FSDP 外层默认按微批数和 DP 均匀平均梯度。为了不改动所有 ``policy_loss`` 函数的统一签名，worker 在外层自动为 4 种内置聚合函数补齐缩放：``token-mean`` 按整个 minibatch 的全局有效 token 占比缩放，``seq-mean-*`` 与多智能体行级/轮次加权场景则改为逐序列独立规约后再按样本数缩放，从而让静态批与动态批的优化目标完全一致。

由于框架无法自动推断自定义聚合函数的归一化语义，通过 ``@register_loss_agg`` 注册的函数会原样执行、不做自动缩放，``algorithm.use_valid_token_scale: True`` 也仅支持内置 ``token-mean``。如果自定义聚合函数需要配合动态批使用，请避免假设每个微批包含相同的序列数或有效 token 数。

在本地 CPU 上直接验证 Loss 与聚合函数（无需启动 Ray）：

.. code-block:: bash

   python -c '
   import torch
   import rlinf.algorithms.losses  # 触发主仓内置注册
   from rlinf.algorithms.registry import get_loss_agg_func, policy_loss

   agg = get_loss_agg_func(
       "seq-mean-token-sum-norm",
       algorithm_cfg={"loss_agg_norm_constant": 4},
   )
   loss, metrics = policy_loss(
       loss_type="actor",
       task_type="reasoning",
       logprobs=torch.zeros(2, 4, requires_grad=True),
       old_logprobs=torch.zeros(2, 4),
       advantages=torch.ones(2, 4),
       loss_mask=torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool),
       clip_ratio_low=0.2,
       clip_ratio_high=0.2,
       loss_agg_func=agg,
   )
   print("loss:", loss.item(), "metrics:", sorted(metrics))
   '

3. 打包与启动
-------------

按代码存放位置选择仓库内集成或外部仓库加载：

.. tab-set::

   .. tab-item:: 主仓库内注册（In-Tree）
      :sync: ext-in-tree

      将实现放入 ``rlinf/algorithms/advantages.py`` 或 ``rlinf/algorithms/losses.py``\ （每个 worker 启动时都会自动导入），然后用注册名称启动训练：

      .. code-block:: bash

         # 具身任务
         rlinf train maniskill_ppo_mlp \
           algorithm.adv_type=centered_reward algorithm.loss_type=clipped_pg

         # 推理 / LLM 任务（基础 YAML 中未声明的配置项需加 + 前缀）
         rlinf train qwen2.5-1.5b-grpo-fsdp \
           algorithm.loss_type=gspo_example \
           algorithm.loss_agg_func=seq-mean-token-sum-norm \
           +algorithm.loss_agg_norm_constant=1024

   .. tab-item:: 外部仓库注册（Out-of-Tree）
      :sync: ext-out-of-tree

      在外部扩展包的 ``register()`` 中导入对应模块，并在启动前导出 ``RLINF_EXT_MODULE``。RLinf 会在配置校验与每个 Ray worker 启动时各加载一次：

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         def register():
             import my_pkg.my_advantages  # 执行 @register_advantage
             import my_pkg.my_losses      # 执行 @register_policy_loss / @register_loss_agg

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext
         # 具身任务
         rlinf train maniskill_ppo_mlp \
           algorithm.adv_type=centered_reward algorithm.loss_type=clipped_pg

         # 推理 / LLM 任务（基础 YAML 中未声明的配置项需加 + 前缀）
         rlinf train qwen2.5-1.5b-grpo-fsdp \
           algorithm.loss_type=gspo_example \
           algorithm.loss_agg_func=seq-mean-token-sum-norm \
           +algorithm.loss_agg_norm_constant=1024

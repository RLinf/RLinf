Add an Algorithm
================

Register a custom advantage estimator, policy loss, or loss aggregation function without touching RLinf's runners or workers. After registration, select advantages with ``algorithm.adv_type`` and policy losses with ``algorithm.loss_type``; LLM and agent configs also select aggregators with ``algorithm.loss_agg_func``.

Extension Points at a Glance
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 28 22 26

   * - Component
     - Register With
     - Selected By
     - Reference File
   * - Advantage
     - ``@register_advantage(name)``
     - ``algorithm.adv_type``
     - ``rlinf/algorithms/advantages.py``
   * - Policy Loss
     - ``@register_policy_loss(name)``
     - ``algorithm.loss_type``
     - ``rlinf/algorithms/losses.py``
   * - Loss Aggregation
     - ``@register_loss_agg(name)``
     - ``algorithm.loss_agg_func``
     - ``rlinf/algorithms/registry.py``

All three registries are per-process. In-tree additions register at module import; out-of-tree repositories register through ``RLINF_EXT_MODULE`` (see :ref:`out-of-tree-extensions`). For custom rewards, see :doc:`Rule-Based Reward <rule_reward>` and :doc:`Model-Based Reward <reward_model>`.

1. Custom Advantage
-------------------

Implement a function decorated with ``@register_advantage(name)`` in ``rlinf/algorithms/advantages.py`` (or in your own extension module). Accept ``**kwargs`` so RLinf can pass shared batch fields, and return a ``(advantages, returns)`` tuple (set ``returns`` to ``None`` for critic-free methods).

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

How the calls fit together:

- ``@register_advantage("centered_reward")`` stores the function and its ``AdvantageSpec`` metadata under its lowercase name. Pass ``requires_group_baseline=True`` when the estimator needs ``algorithm.group_size > 1``.
- ``calculate_adv_and_returns(adv_type="centered_reward", task_type=..., ...)`` dispatches to the registered function. Embodied tasks call any registered ``adv_type`` directly.
- Single-turn reasoning tasks pass 1D ``rewards`` (shape [bsz]), ``loss_mask`` (shape [seq_len, bsz]), ``group_size``, and ``algorithm_cfg`` to custom registered estimators by default, with no actor wrapper required.
- Multi-turn dynamic estimators registered with ``dynamic=True`` operate directly on ``TokenRows`` instead of dense tensors.

Select it in YAML or on the command line:

.. code-block:: yaml

   algorithm:
     adv_type: centered_reward
     normalize_advantages: True

Verify locally on CPU without launching Ray:

.. code-block:: bash

   python -c '
   import torch
   import rlinf.algorithms.advantages  # triggers in-tree registrations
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

Multi-Turn Dynamic Advantages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Multi-turn agent runs use variable-length ``TokenRows`` batches (``agentloop.is_dynamic_rollout_batch: True``). Pass metadata flags to ``@register_advantage`` so RLinf validates the config and routes the estimator automatically:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Flag
     - Meaning
   * - ``dynamic=True``
     - Accepts and returns ``TokenRows`` (lists of 1D tensors) instead of dense 2D tensors.
   * - ``requires_critic=True``
     - Marks an estimator that runs on the critic path and reads ``values``; validated against ``critic.use_critic_model``.
   * - ``requires_group_baseline=True``
     - Enforces ``algorithm.group_size > 1`` during config validation.

Both FSDP and Megatron multi-agent workers pass the same batch and config fields into dynamic estimators:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Argument
     - Contents
   * - ``extra_fields``
     - Dictionary of per-turn training metadata populated from ``DynamicRolloutResult.extra_fields_train`` under the same keys.
   * - ``prompt_lengths``
     - 1D tensor of prompt token counts per turn, used to order turns within a trajectory.
   * - ``is_end``
     - 1D boolean tensor marking terminal turns.
   * - ``gamma``
     - Discount factor from ``algorithm.gamma`` (defaults to ``1.0``).
   * - ``algorithm_cfg``
     - Full ``algorithm`` config mapping for reading estimator-specific YAML parameters.

For example, a custom estimator can combine per-turn rewards with step signals stored in ``DynamicRolloutResult.extra_fields_train["step_signal"]``:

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

2. Custom Policy Loss
---------------------

Implement a function decorated with ``@register_policy_loss(name)`` in ``rlinf/algorithms/losses.py`` (or in your extension module). Accept ``**kwargs`` and assert FP32 inputs for numerical stability. Return ``(loss, metrics_dict)``, where the loss is a scalar tensor and every metric value is a detached scalar tensor on ``loss.device`` (embodied tasks also accept Python floats).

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

How the calls fit together:

- ``@register_policy_loss("clipped_pg")`` registers the loss in ``LOSS_REGISTRY`` under its lowercase name.
- Pass ``requires_value_head=True`` to ``@register_policy_loss`` to require a value head during config validation, or ``supports_importance_sampling_fix=True`` when your custom loss applies importance-sampling correction itself from the forwarded kwargs.
- ``policy_loss(loss_type="clipped_pg", task_type=..., ...)`` preprocesses embodied inputs, calls your function, and post-processes logged metrics.
- Actor workers forward ``algorithm_cfg`` so custom losses can read loss-specific YAML options without subclassing a worker.
- LLM and agent actors also forward optional ``ref_logprobs``, ``rollout_logprobs``, and importance-sampling settings (``importance_sampling_fix`` and ``importance_sampling_clip``) for custom objectives.
- Megatron actors read ``metrics["actor/ratio"]`` only when ``algorithm.early_stop_imp_ratio`` is set; ratio-free losses can omit it by setting ``algorithm.early_stop_imp_ratio: null``.

Select it in YAML or via a CLI override:

.. code-block:: yaml

   algorithm:
     loss_type: clipped_pg
     clip_ratio_low: 0.2
     clip_ratio_high: 0.2

Sequence-Level Losses
~~~~~~~~~~~~~~~~~~~~~

LLM and agent actors pass dense ``[batch, seq_len]`` tensors to ``policy_loss()``. Use ``sequence_masked_sum`` and ``sequence_masked_mean`` to reduce along the token axis safely, including gradients, even with non-finite masked entries or empty rows:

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

Loss Aggregation
~~~~~~~~~~~~~~~~

LLM actors, agent actors, and Megatron critics support built-in aggregators ``token-mean``, ``seq-mean-token-sum``, ``seq-mean-token-mean``, and ``seq-mean-token-sum-norm`` (embodied tasks and synchronous SearchR1 PPO require ``token-mean``).

``seq-mean-token-sum-norm`` divides each sequence's masked token sum by a fixed constant (the actor's response length by default, or ``values.shape[-1]`` in standalone calls). Override it with ``algorithm.loss_agg_norm_constant``:

.. code-block:: yaml

   algorithm:
     loss_agg_func: seq-mean-token-sum-norm
     loss_agg_norm_constant: 1024

Register a custom aggregator ``(values, mask) -> torch.Tensor`` with ``@register_loss_agg(name)``. To read ``algorithm_cfg`` or ``default_norm_constant`` once at worker setup, pass ``factory=True`` and return that callable:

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

**Design note on micro-batch normalization**: Dynamic batching packs unequal sequence and token counts into each micro-batch, while Megatron and FSDP average gradients uniformly across micro-batches and DP ranks. To avoid changing every ``policy_loss`` signature, workers normalize the four built-in aggregators externally—``token-mean`` rescales by global valid tokens across the minibatch, and ``seq-mean-*`` (plus multi-agent row/turn scaling) reduces each sequence independently and rescales by row count so static and dynamic batching optimize the exact same objective.

Because RLinf cannot infer the normalization semantics of arbitrary custom callables, aggregators registered with ``@register_loss_agg`` run as-is without automatic rescaling (and ``algorithm.use_valid_token_scale: True`` requires built-in ``token-mean``). If you pair a custom aggregator with dynamic batching, make sure its output does not assume fixed sequence or token counts per micro-batch.

Verify a loss and aggregator locally on CPU without launching Ray:

.. code-block:: bash

   python -c '
   import torch
   import rlinf.algorithms.losses  # triggers in-tree registrations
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

3. Package and Launch
---------------------

Choose whether to add your algorithm inside the RLinf repository or load it from an external package:

.. tab-set::

   .. tab-item:: In-Tree (Inside RLinf)
      :sync: ext-in-tree

      Place your functions in ``rlinf/algorithms/advantages.py`` or ``rlinf/algorithms/losses.py`` so every worker imports them automatically, then launch with your registered names:

      .. code-block:: bash

         # Embodied
         rlinf train maniskill_ppo_mlp \
           algorithm.adv_type=centered_reward algorithm.loss_type=clipped_pg

         # Reasoning / LLM (prefix keys absent from the base YAML with +)
         rlinf train qwen2.5-1.5b-grpo-fsdp \
           algorithm.loss_type=gspo_example \
           algorithm.loss_agg_func=seq-mean-token-sum-norm \
           +algorithm.loss_agg_norm_constant=1024

   .. tab-item:: Out-of-Tree (External Repo)
      :sync: ext-out-of-tree

      Import your modules inside your external package's ``register()`` hook and export ``RLINF_EXT_MODULE`` before launching. RLinf loads this module once during config validation and once per Ray worker on startup:

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         def register():
             import my_pkg.my_advantages  # executes @register_advantage
             import my_pkg.my_losses      # executes @register_policy_loss / @register_loss_agg

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext
         # Embodied
         rlinf train maniskill_ppo_mlp \
           algorithm.adv_type=centered_reward algorithm.loss_type=clipped_pg

         # Reasoning / LLM (prefix keys absent from the base YAML with +)
         rlinf train qwen2.5-1.5b-grpo-fsdp \
           algorithm.loss_type=gspo_example \
           algorithm.loss_agg_func=seq-mean-token-sum-norm \
           +algorithm.loss_agg_norm_constant=1024

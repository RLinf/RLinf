Proximal Policy Optimization (PPO)
==================================

1. Introduction
---------------

Proximal Policy Optimization (PPO) is one of the most widely used reinforcement learning (RL) algorithms.  
It consists of two key components:

- Actor (Policy Model): generates actions based on the current state.
- Critic (Value Model): evaluates the value of the chosen actions.

PPO is a stable policy-gradient method that improves upon vanilla Policy Gradient.  
It achieves this by constraining the step size of policy updates, thereby enhancing training stability and efficiency.  
In addition, PPO employs Generalized Advantage Estimation (GAE) to reduce the variance of the value estimates.  

PPO was extensively applied in the early stages of RLHF (Reinforcement Learning from Human Feedback).  
However, due to the need for a large critic model (often another LLM), it can incur high computational costs and large training overhead.  

For more details, see the original PPO paper 
`PPO <https://arxiv.org/abs/1707.06347>`_ and its application in RLHF
`InstructGPT <https://arxiv.org/abs/2203.02155>`_.


2. Objective Function
----------------------

Let the policy be :math:`\pi_\theta`.  
For a dataset :math:`\mathcal{D}` containing question-answer pairs :math:`(q,a)`,  
the PPO objective is defined as:

.. math::

   J_{\mathrm{PPO}}(\theta)
   = \mathbb{E}_{(q,a)\sim\mathcal{D},\, o_{\le t}\sim \pi_{\theta_{\mathrm{old}}}(\cdot\mid q)}
   \Big[
     \min\!\Big(
       r_t(\theta)\,\hat{A}_t,\;
       \mathrm{clip}\,\big(r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon\big)\,\hat{A}_t
     \Big)
   \Big],

where

- :math:`r_t(\theta) = \dfrac{\pi_\theta(o_t \mid q, o_{<t})}
  {\pi_{\theta_{\mathrm{old}}}(o_t \mid q, o_{<t})}`  
  is the importance sampling ratio, comparing the new policy with the old policy.

- :math:`\varepsilon` is the clipping range, a hyperparameter that prevents overly large updates.

- :math:`\hat{A}_t` is the advantage estimate at time step :math:`t`.

Using Generalized Advantage Estimation (GAE), the advantage is computed as:

.. math::

   \hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)}
   = \sum_{l=0}^{\infty} (\gamma\lambda)^l \, \delta_{t+l},
   \qquad
   \delta_l = R_l + \gamma V(s_{l+1}) - V(s_l),
   \quad 0 \le \gamma, \lambda \le 1.

Here,

- :math:`\gamma` (discount factor) and :math:`\lambda` (GAE parameter) are hyperparameters.  
- :math:`V(s)` is the value estimate from the critic model.

3. Configuration
-----------------

Our framework supports the use of PPO in both LLM inference tasks and embodied tasks.

3.1. Embodied Tasks
~~~~~~~~~~~~~~~~~~~

Embodied PPO presets live in ``examples/embodiment/config/algorithm/ppo.yaml``. See :doc:`ManiSkill <../../examples/embodied/maniskill>` and ``examples/embodiment/config/maniskill_ppo_openvla_quickstart.yaml`` for a runnable recipe:

.. code-block:: yaml

   algorithm:
      # Core PPO settings
      normalize_advantages: True
      group_size: 1
      adv_type: gae
      loss_type: actor_critic
      loss_agg_func: "token-mean"

      # Algorithm parameters
      kl_beta: 0.0
      entropy_bonus: 0          # Optional: encourage exploration
      clip_ratio_high: 0.2      # PPO clipping parameter (epsilon)
      clip_ratio_low: 0.2       # Should match clip_ratio_high
      clip_ratio_c: null        # Optional dual-clip bound (null disables; finite > 1.0 enables)
      value_clip: 0.2           # Stabilizes value function updates

      gamma: 0.99               # Discount factor for GAE
      gae_lambda: 0.95          # Lambda parameter for GAE
      huber_delta: 10.0         # Delta parameter for Huber loss in value training

Rollout and Actor Importance Sampling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When rollout generation and actor training use different inference implementations,
their action log probabilities may differ even after synchronizing the same weights.
Synchronous embodied PPO can replay the sampled transitions with the actor and apply
the same importance-sampling correction used by reasoning training:

.. code-block:: yaml

   algorithm:
      importance_sampling_fix: True
      importance_sampling_clip: 1.0
      recompute_logprobs: True

With ``algorithm.recompute_logprobs`` enabled, the actor recomputes the old-policy
log-probabilities before training. Let :math:`q` be the rollout behavior policy and
:math:`p` the actor replay policy. The correction multiplies the advantage by
:math:`\min(p/q,\;c)` and uses :math:`p` as the PPO old-policy anchor. The ratio is
calculated at the configured ``logprob_type`` granularity. Value predictions and
GAE still use the values returned by rollout.

This mode requires synchronous, non-pipelined embodied training with
``loss_type: actor`` or ``loss_type: actor_critic``. Monitor
``actor/importance_sampling_weight``, ``actor/importance_sampling_clip_fraction``,
``actor/behav_approx_kl``, and ``actor/recomputed_logprob_abs_diff`` to measure
rollout-actor divergence.

.. _kl-adaptive-clip-bounds:

KL-Adaptive Clip Bounds
^^^^^^^^^^^^^^^^^^^^^^^

Use ``algorithm.kl_clip_target`` to narrow the policy ratio bounds for individual action chunks. For each chunk, the actor computes the conditional KL from the rollout policy to the current policy on the selected denoising transition.

Chunks with KL :math:`D \le D_{\mathrm{target}}` keep the configured bounds :math:`[1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}]` set by ``clip_ratio_low`` and ``clip_ratio_high``. Above the target, both bounds contract by :math:`s = \max\!\big(0.25,\, \sqrt{D_{\mathrm{target}} / D}\big)` to :math:`[1 - s\,\varepsilon_{\mathrm{low}},\, 1 + s\,\varepsilon_{\mathrm{high}}]`. With ``kl_clip_target: 0.05``, a chunk at KL 0.20 halves both distances.

OpenPI supports ``algorithm.kl_clip_target`` when all of the following hold:

- Training runs synchronous, non-pipelined embodied PPO or GRPO (``runner.task_type: embodied``, ``runner.use_training_pipeline: false``) with the ``fsdp`` actor backend and ``huggingface`` rollout backend.
- ``algorithm.loss_type`` is ``actor`` or ``actor_critic``.
- Both ``algorithm.logprob_type`` and ``algorithm.reward_type`` are ``chunk_level``.
- ``algorithm.recompute_logprobs`` is ``false`` so the policy ratio uses the rollout log probabilities.
- OpenPI runs in RL mode (``actor.model.openpi.task: rl``) using Flow-SDE (``noise_method: flow_sde`` with a finite positive ``noise_level``) and matching actor and rollout ``noise_level`` and denoising step counts.
- Single-step scoring is enabled (``joint_logprob: false`` and ``is_nft: false`` under ``openpi``).

Set a finite positive target in the training YAML (or pass ``+algorithm.kl_clip_target=0.05`` on the Hydra CLI, since base algorithm presets omit the key). Omit the key or set it to ``null`` to turn the option off.

.. code-block:: yaml

   algorithm:
     kl_clip_target: 0.05

Recorded metrics (logged under ``train/`` and aggregated across all valid chunks in the rollout update; see :doc:`Training Metrics <../metrics>`):

- ``train/actor/conditional_kl_mean``: Mean conditional KL across valid action chunks.
- ``train/actor/kl_clip_tightened_fraction``: Fraction of valid action chunks whose clip bounds narrowed.
- ``train/actor/kl_clip_extra_fraction``: Fraction of valid action chunks clipped only because of the narrowed bounds.

This option only narrows clip bounds; it does not stop updates early or change the configured number of update epochs.

3.2. LLM Reasoning Tasks
~~~~~~~~~~~~~~~~~~~~~~~~

The configuration for LLM inference tasks is similar to that for embodied tasks.

.. code-block:: yaml

    algorithm:
       # Group size should be 1
       group_size: 1

       # Advantage function
       adv_type: gae
       gamma: 1
       gae_lambda: 1
       normalize_advantages: True

       # The type of actor loss. This is different from embodied tasks,
       # because the actor and critic are not in the same model and cannot perform backward together.
       loss_type: actor
       loss_agg_func: "token-mean"

       # For actor loss
       clip_ratio_c: null        # Optional dual-clip bound (null disables; finite > 1.0 enables)
       clip_ratio_low: 0.2
       clip_ratio_high: 0.2

       # For critic loss
       value_clip: 0.2           # Stabilizes value function updates

Furthermore, in LLM reasoning tasks, we use an independent critic model rather than having the actor and critic share a backbone. This means that in addition to the actor component similar to GRPO, the configuration needs to add a critic component and set up its corresponding placement:

.. code-block:: yaml

    cluster:
      num_nodes: 1
      component_placement:
        # Note the addition of a critic component compared to GRPO
        actor,critic,rollout,reward: all
                
    actor:
      group_name: "ActorGroup"
      training_backend: megatron
      ...
    
    critic:
      use_critic_model: true # This parameter indicates that the critic is a complete model, not just a value head.
      group_name: "CriticGroup"
      training_backend: megatron
      # The rest of the critic configuration is very similar to the actor configuration in the GRPO settings for reasoning.
      ...


In single-turn reasoning, ``rollout/importance_sampling_ess_ratio`` measures how
concentrated the importance weights are before clipping. Each valid response
token has weight :math:`w_i = p_i / q_i`, where the actor recomputes :math:`p_i`
and rollout records :math:`q_i`. Across all :math:`N` valid response tokens on
the data-parallel ranks, the relative effective sample size is
:math:`(\sum_i w_i)^2 / (N \sum_i w_i^2)`. Equal weights give 1. A lower value
means fewer tokens carry most of the weight.

RLinf omits the metric if either set of log probabilities is missing for a
valid token or a valid log ratio is nonfinite. With both sets present and
no valid tokens, RLinf reports 0.


3.3. Multi-Turn Agent Tasks
~~~~~~~~~~~~~~~~~~~~~~~~~~~

See :doc:`Search-R1 training </rst_source/examples/agentic/searchr1/index>` for model and data
setup. Use ``examples/agent/searchr1/config/train_qwen2.5_ppo.yaml``
with these key settings:

.. code-block:: yaml

   runner:
     synchronous: true

   algorithm:
     group_size: 1
     adv_type: gae_dynamic
     gamma: 1.0
     gae_lambda: 1.0
     normalize_advantages: true
     use_valid_token_scale: true
     kl_beta: 0.0
     loss_scales: []
     recompute_logprobs: false

   critic:
     use_critic_model: true

   rollout:
     return_logprobs: true

Launch PPO with the Search-R1 training script:

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_ppo

4. Notes
---------

- Use reward normalization to stabilize training.  
- Monitor KL divergence to detect policy over-updates.  
- For large LLMs, increase batch size to reduce variance.

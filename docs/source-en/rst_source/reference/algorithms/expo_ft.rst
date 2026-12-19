EXPO-FT
========

1. Introduction
---------------

EXPO-FT is an off-policy RL algorithm for vision-language-action (VLA) policies. It selects an action chunk from the proposals of a frozen VLA policy and bounded edits of those proposals. In the two ManiSkill presets, the policy proposes eight chunks and the actor edits each one. Two randomly chosen target critics score all 16 chunks. EXPO-FT executes the chunk with the highest minimum score. Training and evaluation use the same selection rule.

2. Objective Function
---------------------

The critic adds the rewards in the executed chunk. For the next chunk, it selects an action :math:`a'` as above and draws a fresh pair of target critics :math:`i,j` to compute the target:

.. math::

   y = \sum_t r_t + \gamma b \min_{k \in \{i,j\}} \bar Q_k(s', a').

The discount applies once per chunk. The bootstrap mask :math:`b` is zero at termination. On a timeout, ``algorithm.bootstrap_time_limits`` controls whether to bootstrap. The critic target excludes entropy.

The actor learns to edit the action :math:`a` stored in replay. It samples an edited action :math:`\tilde a` and minimizes

.. math::

   L_{\rm actor} = \mathbb E\big[\alpha \log \pi(\tilde a \mid s,a) - Q_{\rm mean}(s,\tilde a)\big].

Here :math:`Q_{\rm mean}` is the mean over the online critics. The edit density includes the tanh and scale corrections. The temperature update uses the same conditional distribution. With ``target_entropy: null``, the target entropy is :math:`\sum_i (\log s_i - 0.5)`, where :math:`s_i` is the edit bound for each action coordinate in the chunk.

3. Key Configuration
--------------------

See :doc:`FlexRLT <../../examples/embodied/flexrlt>` for the launch commands. The joint-action preset is ``examples/embodiment/config/maniskill_prefix_expo_ft_openpi_pi05_async.yaml``. The EEF preinsert preset is ``examples/embodiment/config/maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async.yaml``.

.. list-table::
   :header-rows: 1

   * - Setting
     - ManiSkill presets
     - Meaning
   * - ``algorithm.num_candidates``
     - ``8``
     - Number of action chunks sampled from the frozen policy at each decision.
   * - ``algorithm.num_edits``
     - ``8``
     - Number of proposals to edit, starting with the first. Set to 0 to score only the original proposals.
   * - ``actor.model.actor_head.edit_scale``
     - ``0.02``
     - Maximum edit per action coordinate. The EEF preset uses normalized coordinates.
   * - ``actor.model.critic_head.num_q_heads``
     - ``10``
     - Number of critics in the ensemble. EXPO-FT draws two to score the candidates.
   * - ``algorithm.entropy_tuning.target_entropy``
     - ``null``
     - With ``null``, compute the target entropy from the edit bounds.

.. code-block:: yaml

   algorithm:
     name: expo_ft
     num_candidates: 8
     num_edits: 8
     gamma: 0.99
     bootstrap_time_limits: true
     backup_entropy: false
     entropy_tuning:
       alpha_type: exp
       initial_alpha: 1.0e-5
       target_entropy: null

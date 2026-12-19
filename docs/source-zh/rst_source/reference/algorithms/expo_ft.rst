EXPO-FT
========

1. 简介
-------

EXPO-FT 是面向视觉语言动作（VLA）policy 的离策略强化学习算法。冻结的 VLA policy 提出候选动作块，actor 在给定范围内修正候选动作。两个 ManiSkill 配置都生成 8 组候选，每组各修正一次。随机抽取的两个目标 critic 对这 16 组动作分别打分，取两者较低的分数。训练和评测都执行得分最高的一组。

2. 目标函数
-----------

critic 先累加已执行动作块的奖励，再按上述方法选出下一动作块 :math:`a'`。随后重新抽取两个目标 critic :math:`i,j`，计算目标值：

.. math::

   y = \sum_t r_t + \gamma b \min_{k \in \{i,j\}} \bar Q_k(s', a').

每个动作块只折扣一次。任务终止时，:math:`b=0`。因超时结束时，由 ``algorithm.bootstrap_time_limits`` 决定是否计入下一动作块的价值。critic 的目标不含熵项。

actor 以回放中实际执行的动作 :math:`a` 为起点，采样修正动作 :math:`\tilde a`，并最小化以下损失：

.. math::

   L_{\rm actor} = \mathbb E\big[\alpha \log \pi(\tilde a \mid s,a) - Q_{\rm mean}(s,\tilde a)\big].

:math:`Q_{\rm mean}` 是在线 critic 的平均评分。计算修正动作的概率密度时计入 tanh 变换和缩放。熵温度用同一个条件分布更新。设置 ``target_entropy: null`` 时，目标熵为 :math:`\sum_i (\log s_i - 0.5)`，其中 :math:`s_i` 是动作块中各坐标的修正上限。

3. 关键配置
-----------

启动命令见 :doc:`FlexRLT <../../examples/embodied/flexrlt>`。关节控制使用 ``examples/embodiment/config/maniskill_prefix_expo_ft_openpi_pi05_async.yaml``。末端预插入使用 ``examples/embodiment/config/maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async.yaml``。

.. list-table::
   :header-rows: 1

   * - 配置项
     - ManiSkill 配置值
     - 含义
   * - ``algorithm.num_candidates``
     - ``8``
     - 每次选择动作时，冻结的 policy 采样的候选动作块数。
   * - ``algorithm.num_edits``
     - ``8``
     - 要修正的候选动作块数，从第一个算起。设为 0 时，只给原始候选动作打分。
   * - ``actor.model.actor_head.edit_scale``
     - ``0.02``
     - 每个动作坐标的最大修正量。末端预插入使用归一化坐标。
   * - ``actor.model.critic_head.num_q_heads``
     - ``10``
     - critic 的总数。EXPO-FT 从中抽取两个，给候选动作打分。
   * - ``algorithm.entropy_tuning.target_entropy``
     - ``null``
     - 设为 ``null`` 时，根据各坐标的修正上限计算目标熵。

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

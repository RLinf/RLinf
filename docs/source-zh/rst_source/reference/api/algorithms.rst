Algorithm 接口
==============

查阅 ``rlinf.algorithms.registry``、\ ``rlinf.algorithms.utils`` 与 ``rlinf.utils.utils`` 中的注册装饰器、统一调度入口及 Loss 辅助函数。算法目标函数与配置见 :doc:`../algorithms/index`，新增 Advantage 或 Loss 函数的步骤见 :doc:`../../extending/new_algorithm`。

Advantage 注册表
----------------

.. autoclass:: rlinf.algorithms.registry.AdvantageSpec
   :members:
   :member-order: bysource

.. autofunction:: rlinf.algorithms.registry.register_advantage

.. autofunction:: rlinf.algorithms.registry.get_advantage_spec

.. autofunction:: rlinf.algorithms.registry.get_adv_and_returns

.. autofunction:: rlinf.algorithms.registry.calculate_adv_and_returns

Policy Loss 注册表
------------------

.. autoclass:: rlinf.algorithms.registry.PolicyLossSpec
   :members:
   :member-order: bysource

.. autofunction:: rlinf.algorithms.registry.register_policy_loss

.. autofunction:: rlinf.algorithms.registry.get_policy_loss_spec

.. autofunction:: rlinf.algorithms.registry.get_policy_loss

.. autofunction:: rlinf.algorithms.registry.policy_loss

Loss 聚合注册表
---------------

.. autoclass:: rlinf.algorithms.registry.LossAggSpec
   :members:
   :member-order: bysource

.. autofunction:: rlinf.algorithms.registry.register_loss_agg

.. autofunction:: rlinf.algorithms.registry.get_loss_agg_func

Loss 辅助函数
-------------

.. autofunction:: rlinf.algorithms.utils.build_policy_loss_kwargs

.. autofunction:: rlinf.utils.utils.sequence_masked_sum

.. autofunction:: rlinf.utils.utils.sequence_masked_mean

Loss Scale 与工具调用解析器注册表
---------------------------------

.. autofunction:: rlinf.algorithms.registry.register_loss_scale

.. autofunction:: rlinf.algorithms.registry.get_loss_scales

.. autofunction:: rlinf.algorithms.registry.register_toolcall_parser

.. autofunction:: rlinf.algorithms.registry.get_toolcall_parser

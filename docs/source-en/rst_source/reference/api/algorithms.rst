Algorithm Interface
===================

Look up the registry decorators, dispatch entrypoints, and loss helpers in ``rlinf.algorithms.registry``, ``rlinf.algorithms.utils``, and ``rlinf.utils.utils``. For mathematical objectives and configs, see :doc:`../algorithms/index`; to add a new advantage or loss function, see :doc:`../../extending/new_algorithm`.

Advantage Registry
------------------

.. autoclass:: rlinf.algorithms.registry.AdvantageSpec
   :members:
   :member-order: bysource

.. autofunction:: rlinf.algorithms.registry.register_advantage

.. autofunction:: rlinf.algorithms.registry.get_advantage_spec

.. autofunction:: rlinf.algorithms.registry.get_adv_and_returns

.. autofunction:: rlinf.algorithms.registry.calculate_adv_and_returns

Policy Loss Registry
--------------------

.. autoclass:: rlinf.algorithms.registry.PolicyLossSpec
   :members:
   :member-order: bysource

.. autofunction:: rlinf.algorithms.registry.register_policy_loss

.. autofunction:: rlinf.algorithms.registry.get_policy_loss_spec

.. autofunction:: rlinf.algorithms.registry.get_policy_loss

.. autofunction:: rlinf.algorithms.registry.policy_loss

Loss Aggregation Registry
-------------------------

.. autoclass:: rlinf.algorithms.registry.LossAggSpec
   :members:
   :member-order: bysource

.. autofunction:: rlinf.algorithms.registry.register_loss_agg

.. autofunction:: rlinf.algorithms.registry.get_loss_agg_func

Loss Helpers
------------

.. autofunction:: rlinf.algorithms.utils.build_policy_loss_kwargs

.. autofunction:: rlinf.utils.utils.sequence_masked_sum

.. autofunction:: rlinf.utils.utils.sequence_masked_mean

Loss Scale and Tool-Call Parser Registries
------------------------------------------

.. autofunction:: rlinf.algorithms.registry.register_loss_scale

.. autofunction:: rlinf.algorithms.registry.get_loss_scales

.. autofunction:: rlinf.algorithms.registry.register_toolcall_parser

.. autofunction:: rlinf.algorithms.registry.get_toolcall_parser

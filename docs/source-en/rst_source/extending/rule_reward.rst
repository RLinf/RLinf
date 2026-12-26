Rule-Based Reward
=================

Register a deterministic Python reward scorer for reasoning and agentic tasks without modifying RLinf's runners or workers. When ``reward.use_reward_model`` is ``False``, ``RewardWorker`` resolves ``reward.reward_type`` through ``reward_registry``.

Extension Point at a Glance
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 28 24 26

   * - Component
     - Register With
     - Selected By
     - Reference File
   * - Rule-based reward
     - ``register_reward(name, cls_or_loader)``
     - ``reward.reward_type``
     - ``rlinf/algorithms/rewards/__init__.py``

1. Implement the Scorer
-----------------------

Create a module under ``rlinf/algorithms/rewards/<name>/__init__.py`` (or in your external package) implementing ``__init__(self, config)`` and ``get_reward(self, completions, answers, **kwargs)``:

.. code-block:: python

   # my_pkg/my_rewards.py (or rlinf/algorithms/rewards/exact_match/__init__.py)
   from omegaconf import DictConfig


   class ExactMatchReward:
       def __init__(self, config: DictConfig):
           self.scale = float(config.get("reward_scale", 1.0))

       def get_reward(
           self,
           completions: list[str],
           answers: list[str],
           **kwargs,
       ) -> list[float]:
           return [
               self.scale if pred.strip() == str(ans).strip() else 0.0
               for pred, ans in zip(completions, answers)
           ]

How the calls fit together:

- ``__init__(self, config)`` receives the ``cfg.reward`` section from Hydra.
- ``get_reward(self, completions, answers, **kwargs)`` returns one float score per completion. Set ``reward.use_prompt: True`` in YAML if you also want ``kwargs["prompts"]`` passed in.
- ``register_reward("exact_match", ExactMatchReward)`` registers a reward class or lazy loader in ``reward_registry`` (use ``force=True`` to override an existing entry). Lookup through ``get_rule_based_reward_class`` loads ``RLINF_EXT_MODULE`` automatically before instantiating the scorer.

2. Select in YAML and Verify Locally
------------------------------------

Enable your reward class in a reasoning or agentic YAML:

.. code-block:: yaml

   reward:
     use_reward_model: False
     reward_type: exact_match
     reward_scale: 1.0

Verify registration and scoring locally on CPU without launching Ray:

.. code-block:: bash

   python -c '
   from omegaconf import OmegaConf
   from rlinf.algorithms.rewards import get_rule_based_reward_class, register_reward
   from my_pkg.my_rewards import ExactMatchReward

   register_reward("exact_match", ExactMatchReward, force=True)
   reward_cls = get_rule_based_reward_class("exact_match")
   scorer = reward_cls(OmegaConf.create({"reward_scale": 1.0}))
   assert scorer.get_reward(["42", "0"], ["42", "42"]) == [1.0, 0.0]
   print("loaded:", type(scorer).__name__)
   '

Expected output:

.. code-block:: text

   loaded: ExactMatchReward

3. Register and Launch
----------------------

.. tab-set::

   .. tab-item:: In-Tree (Inside RLinf)
      :sync: ext-in-tree

      Add a lazy entry to ``_BUILTIN_REWARD_IMPORTS`` in ``rlinf/algorithms/rewards/__init__.py`` (do not also call ``register_reward`` at module top level) so every worker registers it automatically at import time:

      .. code-block:: python

         _BUILTIN_REWARD_IMPORTS = {
             # ...
             "exact_match": (
                 "rlinf.algorithms.rewards.exact_match",
                 "ExactMatchReward",
             ),
         }

   .. tab-item:: Out-of-Tree (External Repo)
      :sync: ext-out-of-tree

      Call ``register_reward`` inside your package's ``register()`` hook and export ``RLINF_EXT_MODULE`` before launching (see :ref:`out-of-tree-extensions`):

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         from rlinf.algorithms.rewards import register_reward


         def _load_exact_match():
             from my_pkg.my_rewards import ExactMatchReward

             return ExactMatchReward


         def register():
             register_reward("exact_match", _load_exact_match)

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

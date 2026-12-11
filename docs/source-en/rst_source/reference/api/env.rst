Env Interface
=============

Look up RLinf's env worker, env registry and factory APIs, and real-world env wrapper. To add a new simulator, see :doc:`../../extending/new_env`.

EnvWorker
---------

.. autoclass:: rlinf.workers.env.env_worker.EnvWorker
   :show-inheritance:
   :members:
   :member-order: bysource

Env Registry and Factory
------------------------

.. autoclass:: rlinf.envs.SupportedEnvType
   :members: get
   :member-order: bysource

.. autoclass:: rlinf.envs.EnvRegistration
   :members:
   :member-order: bysource

.. autofunction:: rlinf.envs.register_env

.. autofunction:: rlinf.envs.get_env_registration

.. autofunction:: rlinf.envs.get_env_cls

RealWorldEnv
------------

.. autoclass:: rlinf.envs.real.env.RealWorldEnv
   :show-inheritance:
   :members:
   :member-order: bysource

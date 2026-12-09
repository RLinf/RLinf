Env 接口
========

提供分布式 env worker、按 ``env_type`` 注册与解析环境类的工厂接口，以及真机环境封装类。接入新模拟器的步骤见 :doc:`../../extending/new_env`。

EnvWorker
---------

.. autoclass:: rlinf.workers.env.env_worker.EnvWorker
   :show-inheritance:
   :members:
   :member-order: bysource

环境注册与工厂
--------------

.. autoclass:: rlinf.envs.SupportedEnvType
   :members:
   :undoc-members:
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

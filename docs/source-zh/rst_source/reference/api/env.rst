Env 接口
========

查阅分布式环境 worker、通过 ``env_type`` 解析环境类的工厂接口，以及真机环境封装类。接入新仿真器的步骤见 :doc:`../../extending/new_env`。

EnvWorker
---------

.. autoclass:: rlinf.workers.env.env_worker.EnvWorker
   :show-inheritance:
   :members:
   :member-order: bysource

环境注册表
----------

.. autoclass:: rlinf.envs.registry.EnvRegistry
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.install.manifest.EnvManifest
   :members:
   :member-order: bysource

.. autofunction:: rlinf.envs.registry.register_env

RealWorldEnv
------------

.. autoclass:: rlinf.envs.real.env.RealWorldEnv
   :show-inheritance:
   :members:
   :member-order: bysource

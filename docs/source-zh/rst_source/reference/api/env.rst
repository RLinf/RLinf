Env 接口
========

查阅 RLinf 的环境基类、环境服务运行时、环境注册表、沙箱接口、分布式环境 worker 以及真机环境封装类。接入新 Env 见 :doc:`../../extending/new_env`，开发自定义沙箱后端见 :doc:`../../extending/new_sandbox`。

环境基类
--------

.. autoclass:: rlinf.envs.env.Env
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.env.SandboxedEnv
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.agent_env.AgentEnv
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.agent_env.ToolSpec
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.agent_env.ToolResult
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.agent_env.ToolArgumentError
   :members:
   :member-order: bysource

.. autofunction:: rlinf.envs.agent_env.tool

.. autoclass:: rlinf.envs.env.ActionContext
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.env.EnvConfigPolicy
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.env.EvalResult
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.vector_env.VectorEnv
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.vector_env.BatchVectorEnv
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.shell.ShellEnv
   :show-inheritance:
   :members:
   :member-order: bysource

环境服务
--------

.. autoclass:: rlinf.envs.serving.server.EnvServer
   :members: from_name, from_yaml, from_cfg, from_manifest, from_endpoints, start, close, client, num_envs, env_sizes, wrappers
   :member-order: bysource

.. autoclass:: rlinf.envs.serving.client.EnvClient
   :members: launch, connect, new_session, allocate, refresh, release, close, close_env, sync, reset, step, prepare_actions, chunk_step, evaluate, list_tools, call_tool,
             exec, put_file, get_file, pause, resume, prefetch, fork, cancel_group, wrappers, endpoints, tools, openai_tools, mcp_url
   :member-order: bysource

.. autoclass:: rlinf.envs.wrappers.spec.WrapperSpec
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.wrappers.spec.WrapperContext
   :members:
   :member-order: bysource

.. autofunction:: rlinf.envs.wrappers.spec.build_wrappers_from_cfg

.. autoclass:: rlinf.envs.serving.openenv.OpenEnvAdapter
   :members:
   :member-order: bysource

进程配置
--------

.. autoclass:: rlinf.envs.host.HostCapabilities
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.process.config.ProcessConfig
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.process.config.OffloadMode
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.process.config.StartMethod
   :members:
   :member-order: bysource

.. autofunction:: rlinf.envs.process.worker.per_env

环境注册表
----------

.. autoclass:: rlinf.envs.registry.EnvRegistry
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.manifest.EnvManifest
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.manifest.LazyEnvLoader
   :members:
   :member-order: bysource

.. autofunction:: rlinf.envs.registry.register_env

沙箱接口
--------

.. autoclass:: rlinf.envs.sandbox.base.Sandbox
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.process.ProcessSandbox
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.base.LocalWorkspaceSandbox
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.local.LocalSandbox
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.nono.NonoSandbox
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.bwrap.BwrapSandbox
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.container.ContainerSandbox
   :show-inheritance:
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.base.IsolationLevel
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.env.SandboxMode
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.base.SandboxCapabilities
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.base.SandboxSpec
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.base.ExecResult
   :members:
   :member-order: bysource

.. autoclass:: rlinf.envs.sandbox.registry.SandboxRegistry
   :members:
   :member-order: bysource

EnvWorker
---------

.. autoclass:: rlinf.workers.env.env_worker.EnvWorker
   :show-inheritance:
   :members:
   :member-order: bysource

RealWorldEnv
------------

.. autoclass:: rlinf.envs.real.env.RealWorldEnv
   :show-inheritance:
   :members:
   :member-order: bysource

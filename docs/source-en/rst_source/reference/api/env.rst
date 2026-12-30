Env Interface
=============

Look up RLinf's environment base classes, serving runtime, environment registry, sandbox interface, distributed environment worker, and real-world environment wrapper. To add a new environment, see :doc:`../../extending/new_env`; to add a custom sandbox backend, see :doc:`../../extending/new_sandbox`.

Environment Contracts
---------------------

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

Environment Serving
-------------------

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

Process Configuration
---------------------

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

Environment Registry
--------------------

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

Sandbox Interface
-----------------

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

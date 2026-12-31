沙箱后端
========

内置的进程、本地目录、操作系统沙箱与容器后端无法满足隔离需求（例如需要接入微虚拟机、Kubernetes Pod 或远端执行服务）时，可以实现自定义的 ``Sandbox`` 后端。若只需在 YAML 中配置内置沙箱，请参阅 :doc:`../guides/env_server`。

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 项目
     - 说明
   * - 基类
     - ``Sandbox``\ （复用宿主机本地工作目录时可继承 ``LocalWorkspaceSandbox``）
   * - 注册方式
     - ``@SandboxRegistry.register("<name>")``
   * - 仓库外加载
     - ``RLINF_EXT_MODULE`` 或 ``[project.entry-points."rlinf.sandboxes"]``
   * - 配置项
     - Hydra YAML 中的 ``sandboxes.<alias>.type: <name>``

需要实现的接口
--------------

在 ``probe()`` 中返回 ``SandboxCapabilities``，声明后端支持注入式命令与文件执行（``supports_exec``）、整环境托管（``supports_env_host``），或同时支持两种模式：

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - 方法
     - 是否必需
     - 作用
   * - ``probe()``
     - 是
     - 检测宿主机依赖并返回 ``SandboxCapabilities``\ （含 ``supports_exec`` 与 ``supports_env_host``），缺少运行时提前报错。
   * - ``start(manifest, spec)``
     - 是
     - 按环境配置（``manifest``）与启动规格（``spec``）启动一个沙箱实例。
   * - ``health`` / ``close``
     - 是
     - 检查存活状态，并幂等地释放资源。
   * - ``exec`` / ``put_file`` / ``get_file`` / ``reset``
     - 开启 ``supports_exec`` 时
     - 执行隔离命令、基于工作目录读写文件（拒绝越界路径），并在轨迹间清理工作区。
   * - ``host_env(env_fn, ...)``
     - 开启 ``supports_env_host`` 时
     - 在沙箱内拉起整个 ``Env`` 或 ``VectorEnv`` 并返回代理句柄（参考 ``ProcessSandbox``）。
   * - ``pause`` / ``resume``
     - 可选
     - 在 rollout 与训练更新之间挂起或恢复运行时。
   * - ``endpoints`` / ``is_recyclable()``
     - 可选
     - 映射 ``ports`` 时填充 ``self.endpoints``\ （``{port_name: host:port}``）；若服务实例被写脏后不应回收到预热池，让 ``is_recyclable()`` 返回 ``False``。

实现示例
--------

如果后端在宿主机本地执行命令与文件任务，继承 ``LocalWorkspaceSandbox`` 即可复用工作目录初始化、``start``、文件读写与写时复制克隆，只需实现 ``probe`` 和 ``exec``。远端服务、虚拟机或整环境托管型后端则直接继承 ``Sandbox`` 并实现对应方法。

.. code-block:: python

   from rlinf.envs.sandbox import (
       ExecResult,
       IsolationLevel,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
       SandboxRegistry,
   )


   @SandboxRegistry.register("echo_sandbox")
   class EchoSandbox(LocalWorkspaceSandbox):
       name = "echo_sandbox"

       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(
               isolation=IsolationLevel.NONE, available=True
           )

       async def exec(self, command, *, timeout_s=None, cwd=None, env=None) -> ExecResult:
           if not self.is_alive:
               raise RuntimeError("EchoSandbox is not running.")
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

调用流程
--------

1. 启动任何环境实例前，RLinf 先调用 ``probe()`` 确认宿主机支持情况并校验运行模式是否匹配。
2. 对于注入式环境（``AgentEnv`` 或 ``SandboxedEnv``），``EnvServer`` 调用 ``start(manifest, spec)`` 并在初始化前自动绑定沙箱句柄。
3. 对于整环境托管型沙箱（如 ``ProcessSandbox``），``EnvServer`` 调用 ``host_env(env_fn, ...)`` 在沙箱内运行整个 ``Env`` 或 ``VectorEnv``。
4. 会话结束或服务关闭时，``EnvServer`` 会将健康且可复用的沙箱重置后放回预热池，否则直接关闭释放。

注册与配置
----------

要在 RLinf 主仓库之外暴露自定义沙箱，通过 ``RLINF_EXT_MODULE=<your_pkg.module>`` 加载模块，或在 ``pyproject.toml`` 中声明 ``[project.entry-points."rlinf.sandboxes"]`` 入口点。

注册完成后，在 Hydra YAML 中选用该沙箱：

.. code-block:: yaml

   sandboxes:
     demo:
       type: echo_sandbox

   env:
     train:
       env_type: shell
       sandbox: demo

随后执行 ``rlinf env serve --config <your_config.yaml> --split train`` 启动环境服务（或在 Python 中直接传入 ``EnvClient.launch("shell", sandbox=EchoSandbox())``）。

本地 CPU 验证
-------------

在本地 CPU 上运行以下独立命令（无需 GPU、PyTorch 或 Ray），验证能力探测、文件读写、命令执行、重置与清理：

.. code-block:: bash

   python3 -c '
   import asyncio
   from rlinf.envs.sandbox import (
       ExecResult,
       IsolationLevel,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
       SandboxRegistry,
   )

   @SandboxRegistry.register("echo_sandbox")
   class EchoSandbox(LocalWorkspaceSandbox):
       name = "echo_sandbox"
       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(isolation=IsolationLevel.NONE, available=True)
       async def exec(self, command, *, timeout_s=None, cwd=None, env=None) -> ExecResult:
           if not self.is_alive:
               raise RuntimeError("EchoSandbox is not running.")
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

   async def main():
       sb_cls = SandboxRegistry.get("echo_sandbox")
       assert sb_cls.probe().available
       async with sb_cls() as sb:
           await sb.put_file("note.txt", b"hello")
           assert await sb.get_file("note.txt") == b"hello"
           res = await sb.exec(["ping"])
           assert res.exit_code == 0 and res.stdout.strip() == "echo: ping"
           await sb.reset()
       print("Sandbox backend check passed")

   asyncio.run(main())
   '

沙箱后端
========

内置的本地工作区、操作系统沙箱与容器后端无法满足隔离需求时（例如接入微虚拟机、Kubernetes Pod 或远程执行服务），可以实现自定义 ``Sandbox`` 后端。如果只需在 YAML 中配置内置沙箱，见 :doc:`../guides/env_server`。

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 项目
     - 说明
   * - 基类
     - ``Sandbox``\ （复用本机工作区时可继承 ``LocalWorkspaceSandbox``\ ）
   * - 注册方式
     - ``@SandboxRegistry.register("<name>")``
   * - 仓库外加载
     - ``RLINF_EXT_MODULE`` 或 ``[project.entry-points."rlinf.sandboxes"]``
   * - 配置入口
     - Hydra YAML 中的 ``sandboxes.<alias>.type: <name>``

需要实现的接口
--------------

自定义沙箱需要实现宿主机探测、生命周期管理、命令执行与工作区文件读写：

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - 方法
     - 是否必需
     - 作用
   * - ``probe()``
     - 必需
     - 探测宿主机前置条件并返回 ``SandboxCapabilities``，环境缺失时快速报错。
   * - ``start(manifest, lease)``
     - 必需
     - 按配置（``manifest``）与会话上下文（``lease``）启动沙箱实例。
   * - ``exec(command, ...)``
     - 必需
     - 在隔离环境中执行命令并返回 ``ExecResult``。
   * - ``put_file`` / ``get_file``
     - 必需
     - 按工作区相对路径读写字节数据，并拦截越界路径。
   * - ``health`` / ``reset`` / ``close``
     - 必需
     - 检查存活状态、清理 episode 临时文件，并支持重复调用关闭释放资源。
   * - ``pause`` / ``resume``
     - 可选
     - 在 rollout 与训练更新之间暂停或恢复沙箱执行。

实现示例
--------

如果新后端运行在本机，继承 ``LocalWorkspaceSandbox`` 即可复用工作区管理、``start``、文件读写和写时复制，只需实现 ``probe`` 和 ``exec``；面向远程或虚拟机后端时，直接继承 ``Sandbox`` 并实现上述全部必需方法。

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
               isolation=IsolationLevel.NONE, supports_fork=True, available=True
           )

       async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None) -> ExecResult:
           if not self.is_alive:
               raise RuntimeError("EchoSandbox is not running.")
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

调用流程
--------

1. 启动环境实例前，RLinf 先调用 ``probe()`` 检查宿主机环境。
2. ``EnvServer`` 调用 ``start(manifest, lease)`` 启动预热沙箱或新会话沙箱。
3. 客户端上的 ``exec``、``put_file``、``get_file`` 与 ``fork`` 会直接操作对应实例绑定的沙箱。
4. 会话结束或服务退出时，``EnvServer`` 重置健康沙箱以供复用，或调用 ``close()`` 清理资源。

注册与配置
----------

在仓库外提供自定义沙箱后端时，用 ``RLINF_EXT_MODULE=<your_pkg.module>`` 加载模块，或在 ``pyproject.toml`` 中声明 ``[project.entry-points."rlinf.sandboxes"]`` 入口点。

注册完成后，在 Hydra YAML 中引用该沙箱：

.. code-block:: yaml

   sandboxes:
     demo:
       type: echo_sandbox

   env:
     train:
       env_type: python_sandbox
       sandbox: demo

随后运行 ``rlinf train <your_config.yaml>`` 启动训练（或在 Python 中直接传入 ``EnvClient.launch(..., sandbox=EchoSandbox())``）。

本地 CPU 验证
-------------

在纯 CPU 环境下运行下面的独立命令（无需 GPU、PyTorch 或 Ray），验证探测、文件读写、命令执行、重置与资源回收：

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
           return SandboxCapabilities(isolation=IsolationLevel.NONE, supports_fork=True, available=True)
       async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None) -> ExecResult:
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

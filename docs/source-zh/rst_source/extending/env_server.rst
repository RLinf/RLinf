自定义环境与沙箱
================

本页说明如何在不修改 RLinf 核心代码的情况下编写并注册自定义 Python 环境、实现纯 Python ``Sandbox`` 隔离后端，以及连接外部 OpenEnv 服务。这些组件都运行在 ``EnvServer`` 与 ``EnvClient`` 之上，自动复用 :doc:`../concepts/http_transport`。

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - 扩展组件
     - 扩展点
     - 作用
   * - 单实例或批量环境
     - ``Env`` / ``VectorEnv`` 与 ``@register_env``
     - 实现任务 ``reset`` / ``step`` 逻辑及自定义公开方法，由 ``EnvServer`` 托管
   * - 仓库外环境包
     - ``manifest.yaml`` 或 ``RLINF_EXT_MODULE``
     - 按 ``--dir`` 隔离安装或跨进程动态注册，无需 fork RLinf
   * - 自定义沙箱后端
     - ``Sandbox`` 与 ``@SandboxRegistry.register``
     - 宿主机能力探测、隔离命令执行、文件读写与重置生命周期
   * - 外部 OpenEnv 服务
     - ``OpenEnvAdapter`` 与 ``openenv.yaml``
     - 以标准 JSON 对接 ``/reset``、``/step``、``/state`` 与 ``/mcp``

自定义环境（``Env`` 与 ``VectorEnv``）
--------------------------------------

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - 方法或属性
     - 是否必需
     - 作用
   * - ``reset(*, seed, options)``
     - 必需
     - 重置 episode 状态并返回 ``(observation, info)``。
   * - ``step(action)``
     - 必需
     - 推进单步并返回 ``(obs, reward, terminated, truncated, info)``\ （专用 worker 也可返回自定义字典）。
   * - ``evaluate(sample)``
     - 可选
     - 对当前 episode 打分，返回浮点数或 ``EvalResult``。
   * - ``physical`` 与 ``hold()``
     - 可选
     - 真机任务设为 ``physical = True``；遇到故障或租约超时时，``EnvServer`` 会自动触发 ``hold()``。
   * - 任意公开方法
     - 可选
     - 启动时自动加入 ``EnvServer`` 的 RPC 白名单，可在 ``EnvClient`` 上直接调用。

实现示例
~~~~~~~~

单实例任务继承 ``Env``，批量仿真器继承 ``VectorEnv``；加上 ``@register_env`` 后，CLI 与 YAML 即可按名称解析：

.. code-block:: python

   from rlinf.envs import Env, EvalResult, register_env


   @register_env("grid_goal", mode="session", sandbox="venv")
   class GridGoalEnv(Env):
       def __init__(self) -> None:
           self.pos = 0
           self.goal = 5

       def reset(self, *, seed=None, options=None):
           self.pos = int(seed or 0)
           self.goal = int((options or {}).get("goal", 5))
           return {"pos": self.pos}, {"goal": self.goal}

       def step(self, action):
           self.pos += int(action)
           done = self.pos >= self.goal
           return {"pos": self.pos}, float(done), done, False, {}

       def set_goal(self, goal: int) -> int:
           self.goal = int(goal)
           return self.goal

       def evaluate(self, sample=None) -> EvalResult:
           hit = self.pos >= self.goal
           return EvalResult(reward=1.0 if hit else 0.0, success=hit)

在仓库外接入并让 Ray worker 与 ``rlinf env`` 命令识别，可选以下三种方式：

- 导出 ``RLINF_EXT_MODULE=my_pkg.rlinf_ext``，并在模块内提供 ``register()`` 函数。
- 在包元数据中声明 ``[project.entry-points."rlinf.envs"]`` 入口点。
- 编写 ``manifest.yaml`` 并运行 ``rlinf env install ./my_env --dir ./.rlinf`` 安装：

.. code-block:: yaml

   name: grid_goal
   mode: session
   sandbox: venv
   loader: "my_pkg.grid_env:GridGoalEnv"
   deps:
     - "numpy>=1.26"
   verify_import: "my_pkg.grid_env"

安装或注册完成后，可以在 Python 中通过 ``EnvServer.from_name("grid_goal", dir="./.rlinf")`` 按名称启动，或在训练 YAML 中设置 ``env.train.env_type: grid_goal``。

调用流程
~~~~~~~~

1. ``EnvServer`` 维护固定容量的槽位池（单实例任务按 ``num_envs`` 分配，批量 ``VectorEnv`` 按 ``num_slots`` 分配），收集环境与服务端 wrapper 上的公开方法，通过 ``HTTPServer`` 对外提供服务。
2. ``EnvClient`` 在 ``connect()`` 时拉取一次 ``GET /health``，缓存静态元数据与方法白名单，并协商最快的底层传输通道（装有 PyTorch 时自动升级为 ``connection``，否则使用 ``ws-stream``）。
3. ``reset()``、``step()``、``evaluate()`` 及转发的公开方法（如 ``env.set_goal(8)``）在槽位专属工作线程上执行，零 pickle 返回结果。
4. 调用 ``close()`` 时客户端立即发送 ``POST /release`` 释放槽位，供下一轮任务复用。

自定义沙箱后端（``Sandbox``）
-----------------------------

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - 方法
     - 是否必需
     - 作用
   * - ``probe()``
     - 必需
     - 检查宿主机能力并返回 ``SandboxCapabilities``，环境不满足时快速报错。
   * - ``start(manifest, lease)``
     - 必需
     - 将未启动的配置蓝图拉起为运行实例，并在需要时填充 ``endpoints``。
   * - ``exec(command, ...)``
     - 必需
     - 在隔离环境中执行命令并返回 ``ExecResult``。
   * - ``put_file`` / ``get_file``
     - 必需
     - 按相对路径读写工作区字节数据，并拦截路径越界。
   * - ``health`` / ``reset`` / ``close``
     - 必需
     - 检查存活状态、清理 episode 临时文件并幂等回收资源。
   * - ``pause`` / ``resume``
     - 可选
     - 在 rollout 与参数更新阶段之间暂停或恢复沙箱执行。

实现示例
~~~~~~~~

复用本地工作区与写时复制能力时继承 ``LocalWorkspaceSandbox``，否则直接继承 ``Sandbox`` 并用 ``@SandboxRegistry.register`` 注册类型名：

.. code-block:: python

   from rlinf.envs.sandbox import (
       ExecResult,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
       SandboxRegistry,
   )


   @SandboxRegistry.register("echo_sandbox")
   class EchoSandbox(LocalWorkspaceSandbox):
       name = "echo_sandbox"

       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(isolation="none", supports_fork=True, available=True)

       async def start(self, manifest=None, lease=None):
           self._require_unstarted()
           resolved = self._resolve_lease(manifest, lease)
           self._init_local_workspace(resolved)
           return self

       async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None) -> ExecResult:
           self._require_alive()
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

注册完成后（无论是进程内导入、通过 ``RLINF_EXT_MODULE``，还是通过 ``[project.entry-points."rlinf.sandboxes"]`` 入口点），YAML 中的 ``sandboxes: {demo: {type: echo_sandbox}}`` 与 Python 中的 ``SandboxRegistry.get("echo_sandbox")()`` 都会自动解析该后端。

调用流程
~~~~~~~~

1. ``SandboxRegistry.resolve()`` 在启动槽位前克隆未启动蓝图并调用 ``probe()`` 校验宿主机条件。
2. ``EnvServer`` 通过 ``await sandbox.start(manifest, lease)`` 启动预热池或按租约拉起的沙箱实例。
3. ``EnvClient.exec()``、``put_file()``、``get_file()`` 与 ``fork()`` 直接转发到绑定槽位的沙箱。
4. 租约释放或服务退出时，``EnvServer`` 将健康实例重置后放回预热池，或调用 ``await sandbox.close()`` 回收。

连接 OpenEnv 服务
-----------------

``OpenEnvAdapter`` 可将 ``openenv.yaml`` 解析为 ``rlinf env install`` 所需的清单，并以标准 JSON 调用任意实现 OpenEnv ``/reset``、``/step``、``/state`` 路由的服务端（包括 ``EnvServer`` 本身），同时也支持访问开启了 MCP 的 OpenEnv 服务上的 ``/mcp`` 路由：

.. code-block:: python

   import asyncio
   from rlinf.envs import OpenEnvAdapter


   async def main() -> None:
       async with OpenEnvAdapter("http://127.0.0.1:8000", env_name="my_openenv") as env:
           obs, info = await env.reset(seed=0)
           obs, reward, done, truncated, info = await env.step({"action": "noop"})
           state = await env.state()
           print(obs, reward, state.step_count)


   asyncio.run(main())

本地 CPU 快速验证
-----------------

在纯 CPU 环境下运行下面的独立命令（无需 GPU、PyTorch 或 Ray），验证服务启动、透明方法转发与状态分叉：

.. code-block:: bash

   python3 -c '
   import asyncio
   from rlinf.envs import Env, EnvServer

   class CheckEnv(Env):
       def __init__(self): self.v = 0
       def reset(self, *, seed=None, options=None):
           self.v = int(seed or 0); return {"v": self.v}, {}
       def step(self, action):
           self.v += int(action); return {"v": self.v}, float(self.v), False, False, {}
       def scale(self, k: int) -> int:
           self.v *= int(k); return self.v

   async def main():
       async with EnvServer(CheckEnv, num_envs=4) as srv:
           async with srv.client() as c:
               obs, _ = await c.reset(seed=3)
               assert obs == {"v": 3} and await c.scale(2) == 6
               b0, b1 = await c.fork(2)
               o0, *_ = await b0.step(1)
               o1, *_ = await b1.step(10)
               assert o0 == {"v": 7} and o1 == {"v": 16}
               await b0.close(); await b1.close()
       print("EnvServer local verification passed")

   asyncio.run(main())
   '

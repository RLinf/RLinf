自定义环境与沙箱
================

无需修改 RLinf 核心源码，即可在外部仓库注册自定义环境或接入自定义沙箱。注册完成后，``EnvPool``\ 、``EnvServer``\ 、``rlinf env`` 和 ``EnvWorker`` 都可以直接使用。

快速总览
--------

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - 扩展组件
     - 扩展点
     - 职责
   * - 自定义环境
     - ``@EnvRegistry.register`` 或 ``rlinf.envs`` entry point
     - 向 ``EnvPool`` 和 ``EnvWorker`` 声明模式、沙箱与加载器
   * - 自定义沙箱
     - ``@SandboxRegistry.register`` 与 ``Sandbox`` / ``LocalWorkspaceSandbox``
     - 探测宿主机能力、管理沙箱生命周期、执行命令与读写文件
   * - 本地 CPU 验证
     - 独立 Python 命令
     - 无需 GPU 和 Ray，直接验证注册、步进与回收

1. 注册自定义环境
-----------------

外部环境支持三种注册方式：进程内使用 ``@EnvRegistry.register`` 装饰器、在 ``pyproject.toml`` 中声明 ``[project.entry-points."rlinf.envs"]``\ ，或在启动前设置 ``RLINF_EXT_MODULE``\ 。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - 接口契约
     - 是否必需
     - 作用
   * - ``EnvManifest`` / ``@EnvRegistry.register``
     - 必需
     - 声明 ``mode``\ （\ ``"vector"`` 或 ``"session"``\ ）、``sandbox``\ 、``loader`` 与可选的 ``action_preparer``
   * - ``reset()`` 与 ``step(actions)``
     - 向量模式必需
     - 与 ``num_envs`` 匹配的批量重置和步进方法
   * - ``chunk_step(actions)``
     - 可选
     - 具身训练 worker 使用的多步 action chunk 步进接口（未实现时自动按步回退到 ``step()``\ ）

实现示例
~~~~~~~~

在自己的代码库中创建 ``my_env_plugin.py``\ ：

.. code-block:: python

   import torch
   from rlinf.envs import EnvRegistry


   @EnvRegistry.register("counter_vec", mode="vector", sandbox="venv")
   class CounterVecEnv:
       """运行在 CPU 上的最小向量环境示例。"""

       def __init__(self, num_envs: int = 1, **_kwargs):
           self.num_envs = num_envs
           self.seed = 0
           self.is_start = True
           self._state = torch.zeros((num_envs, 1), dtype=torch.float32)

       def reset(self):
           self._state.zero_()
           return {"state": self._state.clone()}, {}

       def step(self, actions):
           self._state += actions
           reward = self._state.squeeze(-1)
           done = torch.zeros(self.num_envs, dtype=torch.bool)
           return {"state": self._state.clone()}, reward, done, done.clone(), {}


   def register() -> None:
       """设置 RLINF_EXT_MODULE=my_env_plugin 后由每个 worker 自动调用。"""

Ray worker 运行在独立进程中。启动前设置 ``RLINF_EXT_MODULE=my_env_plugin``\ ，或在 ``pyproject.toml`` 中声明 ``rlinf.envs`` entry point，所有 worker 就会自动加载这个环境。

调用流程
~~~~~~~~

1. ``EnvRegistry.get("counter_vec")`` 加载 entry point 与 ``RLINF_EXT_MODULE`` 钩子，返回注册的 ``EnvManifest``\ 。
2. ``EnvPool("counter_vec", num_envs=4).sync()`` 解析加载器，并在调用线程直接构造 CounterVecEnv。
3. 训练 worker 或独立脚本通过同一环境池句柄调用 ``reset()``\ 、``step()`` 与 ``close()``\ 。

2. 新增自定义沙箱
-----------------

继承 ``Sandbox``\ （宿主机目录沙箱可直接继承 ``LocalWorkspaceSandbox``\ ），即可接入自定义隔离后端，例如内核沙箱或虚拟机启动器。同一个子类既保存强类型配置，也实现运行期的启停与执行接口。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - 方法
     - 是否必需
     - 作用
   * - ``Sandbox.probe()``
     - 必需
     - 探测宿主机支持情况并返回 ``SandboxCapabilities``
   * - ``Sandbox.start(manifest, lease)``
     - 必需
     - 准备隔离工作区并启动当前沙箱实例
   * - ``Sandbox.close()``
     - 必需（\ ``LocalWorkspaceSandbox`` 已内置）
     - 幂等停止沙箱并清理工作区资源
   * - ``Sandbox.exec(...)``
     - 必需
     - 在隔离沙箱中执行命令并返回 ``ExecResult``
   * - ``put_file`` / ``get_file`` / ``health`` / ``reset``
     - 必需（\ ``LocalWorkspaceSandbox`` 已内置）
     - 读写工作区文件、检查存活状态与清空回合临时文件
   * - ``Sandbox.to_config()``
     - 可选
     - 序列化自定义 ``__init__`` 字段，确保 ``clone()`` 与 ``EnvPool`` 保留这些配置

实现示例
~~~~~~~~

.. code-block:: python

   from collections.abc import Sequence

   from rlinf.envs import EnvManifest, SandboxRegistry
   from rlinf.envs.sandbox import (
       CoWWorkspaceMixin,
       ExecResult,
       LeaseSpec,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
   )


   @SandboxRegistry.register("prefix_demo", force=True)
   class PrefixSandbox(LocalWorkspaceSandbox):
       """使用写时复制工作区的示例 Sandbox。"""

       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(
               isolation="none", available=True, supports_fork=True
           )

       async def start(
           self,
           manifest: EnvManifest | None = None,
           lease: LeaseSpec | None = None,
       ) -> "PrefixSandbox":
           self._require_unstarted()
           resolved = self._resolve_lease(manifest, lease)
           workdir = self._init_local_workspace(resolved)
           self._runtime_env = self.build_minimal_sandbox_env(
               home_dir=str(workdir),
               manifest_env=manifest.env_vars if manifest is not None else None,
               sandbox_env=self.env_vars,
               lease_env=resolved.env_vars,
           )
           return self

       async def exec(
           self,
           command: str | Sequence[str],
           *,
           timeout_s: float = 30.0,
           cwd: str | None = None,
           env: dict[str, str] | None = None,
       ) -> ExecResult:
           self._require_alive()
           assert self.workdir is not None
           run_cwd = (
               CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
               if cwd
               else self.workdir
           )
           argv = ["/bin/sh", "-c", command] if isinstance(command, str) else list(command)
           merged_env = {**self._runtime_env, **(env or {})}
           return await self.run_subprocess_exec(
               argv, cwd=run_cwd, env=merged_env, timeout_s=timeout_s
           )

调用流程
~~~~~~~~

1. ``SandboxRegistry.resolve(manifest, override=PrefixSandbox())`` 调用 ``probe()`` 并克隆强类型蓝图。
2. 调用方进入 ``await pool.acquire()``\ （或独立执行 ``async with PrefixSandbox() as sb:``\ ）后，RLinf 调用 ``start()`` 分配工作区并启动沙箱。
3. 会话方法分别委托给 ``exec()`` 与文件接口，``session.fork(n)`` 克隆蓝图后携带父目录 ``base_workdir`` 调用 ``start()``\ 。
4. 退出上下文时，幂等调用 ``close()`` 回收工作区。

3. 本地 CPU 验证
----------------

在本地直接运行下面的命令，不依赖 GPU 和 Ray 即可验证环境注册、步进与关闭：

.. code-block:: bash

   RLINF_EXT_MODULE=my_env_plugin python3 -c "
   import torch
   from rlinf.envs import EnvPool

   with EnvPool('counter_vec', num_envs=4).sync() as pool:
       obs, _ = pool.reset()
       next_obs, reward, done, _, _ = pool.step(torch.ones((4, 1)))
       assert next_obs['state'].shape == (4, 1)
       assert float(reward[0]) == 1.0
       print('counter_vec verified:', reward.tolist())
   "

延伸阅读
--------

- 使用 CLI 安装隔离环境和启动预热服务，见 :doc:`../guides/env_pool`\ 。
- 了解环境池与强类型沙箱的设计，见 :doc:`../concepts/env_pool`\ 。
- 接入仓内完整物理仿真器，见 :doc:`new_env`\ 。

新增 Env
========

在 RLinf 中接入自定义 Python 任务、多进程 CPU 模拟器、原生批量 GPU 模拟器或外部 OpenEnv 服务，即可通过 ``EnvServer`` 和 ``EnvClient`` 在训练脚本与 Hydra 配置里直接驱动。仓库外的自定义 Env 无需 fork RLinf，可以直接注册或启动。

.. list-table::
   :header-rows: 1
   :widths: 24 32 44

   * - Env 类型
     - 基类或适配器
     - 适用场景
   * - 单实例任务
     - ``Env``
     - Agent 任务、游戏或评测基准，1 个对象负责 1 条 episode
   * - 多进程 CPU 模拟器
     - ``BatchVectorEnv``
     - 单场景 CPU 模拟器（如 MuJoCo、LIBERO、CALVIN），用 ``N`` 个子进程并行加速
   * - 原生批量模拟器
     - ``VectorEnv``\ （或 ``gym.Env``\ ）
     - GPU 物理引擎或原生支持一次步进 ``num_envs`` 路的模拟器
   * - 外部 OpenEnv 服务
     - ``OpenEnvAdapter`` 与 ``openenv.yaml``
     - 已经提供 OpenEnv HTTP 或 MCP 接口的独立服务
   * - 真机硬件与任务
     - 见 :doc:`new_robot` 与 :doc:`new_task`
     - 接入新真机硬件，或在已支持真机上定义新任务

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_dev_paths_zh.svg
   :align: center
   :width: 100%
   :alt: 向 RLinf 接入 Env 的四条开发路径：单实例 Env、多进程 BatchVectorEnv、原生批量 VectorEnv 与外部 OpenEnvAdapter，统一接入 EnvRegistry 与 EnvServer

   向 RLinf 接入 Env 的四条路径，最终统一汇入同一套注册表与运行时。

单实例 Env
----------

如果一个 Python 对象对应一条独立 episode（如代码任务、交互式评测或轻量模拟器），从单实例 ``Env`` 起步。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - 方法
     - 是否必需
     - 作用
   * - ``reset(*, seed, options)``
     - 必需
     - 重置 episode 状态并返回 ``(obs, info)``。
   * - ``step(action)``
     - 必需
     - 推进单步并返回 ``(obs, reward, terminated, truncated, info)``。
   * - ``evaluate(sample)``
     - 可选
     - 对当前 episode 打分，返回浮点数或 ``EvalResult``。
   * - ``on_release()``
     - 可选
     - 客户端释放复用实例时，清理本轮 episode 状态。
   * - ``static_spec(cfg)``
     - 可选
     - 返回静态元数据（如 schema），供客户端在首次 ``reset`` 前连接时读取。
   * - 自定义公开方法
     - 可选
     - 所有公开的 ``def`` 或 ``async def`` 方法都会自动暴露在 ``EnvClient`` 上。

实现示例
~~~~~~~~

继承 ``Env``，实现 ``reset`` 与 ``step``，并按需添加供客户端调用的公开方法（如 ``set_goal``）：

.. code-block:: python

   from rlinf.envs import Env, EvalResult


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

需要把每个托管实例放进独立子进程（如运行非线程安全的 C++ / OpenGL 引擎，或配置线程上限与 CPU 绑核）时，向 ``EnvServer`` 或 ``EnvClient.launch`` 传入 ``process=True`` 或 ``ProcessConfig``。

调用流程
~~~~~~~~

1. ``EnvServer`` 托管 ``num_envs`` 个单实例环境，并通过 HTTP 对外提供该类的公开方法。
2. ``EnvClient`` 建立连接并独占 1 个环境实例（也可用 ``client[i]`` 直接按索引绑定）。
3. 客户端上的 ``reset``、``step``、``evaluate`` 以及自定义公开方法会在绑定实例上执行并返回结果。
4. 关闭客户端后，对应实例立即归还，供后续任务复用。

多进程并行 Env（BatchVectorEnv）
--------------------------------

底层模拟器一次只跑单个 CPU 场景时，用 ``BatchVectorEnv`` 在并行子进程中运行 ``N`` 份实例，并用本地共享内存 IPC 暴露为单个 ``VectorEnv``。每个子进程独占 OpenGL/EGL 主线程、绕开 Python GIL，并直接应用 ``ProcessConfig`` 的线程上限、绑核与进程重启卸载配置。

核心接口
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 接口
     - 作用
   * - ``BatchVectorEnv(env_fns, ...)``
     - 传入单个工厂函数配合 ``num_envs=N``，或直接传入 ``N`` 个工厂函数列表；可通过 ``process=ProcessConfig(...)`` 调优子进程，传入 ``in_process=True`` 可单进程调试。
   * - ``reset`` / ``step`` / ``chunk_step``
     - 并行驱动全部或 ``env_ids`` 指定的子进程，自动堆叠同构 NumPy 数组、PyTorch 张量或嵌套字典。
   * - ``vec[i].method(...)``
     - 调用第 ``i`` 个子进程的任意公开方法，直接返回该子进程的原始结果。
   * - ``vec.on(ids).method(...)``
     - 仅在 ``ids`` 指定的子进程子集上按顺序执行调用。
   * - ``per_env(values)``
     - 在 ``call(...)``、``on(ids)`` 或广播自定义方法时，把参数列表一对一分发给各子进程。
   * - ``offload()`` / ``onload()``
     - 配置 ``offload="process_respawn"`` 后，用 ``get_state() -> bytes`` 保存状态并退出子进程释放内存，恢复时自动重启并调用 ``load_state(...)``。

实现示例
~~~~~~~~

本地直接并行运行单实例 ``Env`` 时，把类或工厂列表传给 ``BatchVectorEnv`` 即可：

.. code-block:: python

   from rlinf.envs import BatchVectorEnv, ProcessConfig, per_env

   with BatchVectorEnv(
       GridGoalEnv,
       num_envs=4,
       process=ProcessConfig(num_threads=2),
   ) as vec:
       obs, info = vec.reset(seed=0)
       vec[0].set_goal(8)
       vec.on([1, 2]).set_goal(per_env([6, 7]))
       obs, rewards, terminated, truncated, info = vec.step([1, 2, 1, 3])

如果要把单场景 CPU 模拟器接入 Hydra 训练配置，在 ``VectorEnv`` 子类内部组合 ``BatchVectorEnv`` 并传入 ``ProcessConfig.from_cfg(cfg)``，这样 YAML 里的 ``process:`` 参数会直接作用于子进程池：

.. code-block:: python

   from rlinf.envs import BatchVectorEnv, ProcessConfig, VectorEnv


   class MultiGridSimulator(VectorEnv):
       def __init__(self, cfg, num_envs: int, seed_offset: int = 0, **_kwargs):
           self.num_envs = num_envs
           self.device = "cpu"
           self.env = BatchVectorEnv(
               GridGoalEnv,
               num_envs=num_envs,
               process=ProcessConfig.from_cfg(cfg),
           )

       def reset(self, *, seed=None, options=None, env_ids=None):
           return self.env.reset(seed=seed, options=options, env_ids=env_ids)

       def step(self, actions):
           return self.env.step(actions)

       def close(self) -> None:
           self.env.close()

调用流程
~~~~~~~~

1. ``BatchVectorEnv`` 拉起 ``N`` 个常驻子进程，在子进程内应用 ``ProcessConfig``\ （线程数、绑核、环境变量）并建立本地共享内存 IPC 连接。
2. 向量化调用将动作并行分发给各子进程，收回结果后自动堆叠同构观测。
3. 单实例与子集调用（``vec[i]`` 与 ``vec.on(ids)``\ ）只唤醒目标子进程，其余子进程保持空闲。
4. 声明 ``manages_subprocesses=True``\ （见 `仓库内置模拟器注册`_）后，``EnvServer`` 直接在服务进程内持有该封装类，由 ``BatchVectorEnv`` 负责唯一一层子进程。

原生批量模拟器 Env
------------------

底层模拟器原生支持一次推进 ``num_envs`` 个并行场景时（例如 ManiSkill、IsaacLab 等 GPU 物理引擎），直接实现批量接口。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - 方法或属性
     - 是否必需
     - 作用
   * - ``__init__(cfg, num_envs, ...)``
     - 必需
     - 接收 Hydra 配置、``num_envs``、``seed_offset``、``total_num_processes`` 与 ``worker_info``，按 ``cfg.seed + seed_offset`` 设置随机种子。
   * - ``reset(*, seed, options, env_ids)``
     - 必需
     - 重置全部或指定索引的场景，返回首维为 ``num_envs`` 的 ``(obs, info)``。
   * - ``step(actions)``
     - 必需
     - 接收形状为 ``[num_envs, action_dim]`` 的动作，返回 ``(obs, reward, terminated, truncated, info)``。
   * - ``num_envs`` 与 ``device``
     - 必需
     - 向 worker 声明并行数与张量所在设备。
   * - ``chunk_step(chunk_actions)``
     - 可选
     - 供输出多步动作块的具身 policy 直接调用。
   * - ``prepare_actions(raw_chunk_actions, context)``
     - 可选
     - 在 ``chunk_step`` 之前对 policy 动作块做缩放、夹爪二值化或坐标变换。
   * - ``get_state()`` / ``load_state()``
     - 可选
     - 模拟器与训练 worker 共享 GPU 时，用于显存状态卸载与恢复。

已有的 ``gym.Env`` 模拟器封装只要满足上述接口并在注册时声明 ``mode=EnvMode.VECTOR``，同样可以直接接入。

实现示例
~~~~~~~~

下面用 ``VectorEnv`` 和 PyTorch 实现了一个可在 CPU 上直接运行的二维点位到达环境：

.. code-block:: python

   import numpy as np
   import torch

   from rlinf.envs import VectorEnv


   class PointReachEnv(VectorEnv):
       """运行在 CPU 上的批量二维点位到达环境。"""

       def __init__(
           self,
           cfg,
           num_envs: int,
           seed_offset: int = 0,
           total_num_processes: int = 1,
           worker_info=None,
       ):
           self.cfg = cfg
           self.num_envs = num_envs
           self.seed = cfg.seed + seed_offset
           self.max_episode_steps = cfg.max_episode_steps
           self.device = torch.device("cpu")
           self._generator = torch.Generator(device=self.device).manual_seed(self.seed)

           self.pos = torch.zeros(self.num_envs, 2, device=self.device)
           self.target = torch.zeros(self.num_envs, 2, device=self.device)
           self.elapsed_steps = torch.zeros(
               self.num_envs, dtype=torch.long, device=self.device
           )

       def _get_obs(self) -> dict[str, torch.Tensor]:
           return {"states": torch.cat([self.pos, self.target], dim=-1)}

       def reset(self, *, seed=None, options=None, env_ids=None):
           if seed is not None:
               self._generator.manual_seed(seed)
           self.pos.zero_()
           self.target = (
               torch.rand(self.num_envs, 2, generator=self._generator, device=self.device)
               * 2.0
               - 1.0
           )
           self.elapsed_steps.zero_()
           return self._get_obs(), {}

       def step(self, actions: torch.Tensor | np.ndarray):
           actions = torch.as_tensor(
               actions, dtype=torch.float32, device=self.device
           ).clamp(-1.0, 1.0)
           self.pos = self.pos + 0.1 * actions
           self.elapsed_steps += 1

           dist = torch.linalg.norm(self.pos - self.target, dim=-1)
           reward = -dist
           terminated = dist < 0.05
           truncated = self.elapsed_steps >= self.max_episode_steps
           info = {"distance": dist, "success": terminated}
           return self._get_obs(), reward, terminated, truncated, info

.. dropdown:: 可选：GPU 状态卸载（``get_state`` 与 ``load_state``）

   GPU 模拟器需要与训练 worker 共享显存并开启 ``enable_offload: true`` 时，``EnvServer`` 会自动在可重启子进程中运行环境。卸载时子进程退出以彻底释放显存，服务进程保持运行。

   在环境类上实现 ``get_state`` 和 ``load_state``\ （如果首次 ``reset`` 前就触发卸载，返回 ``None``）：

   .. code-block:: python

      import io
      import torch


      class PointReachOffloadEnv(PointReachEnv):
          def get_state(self) -> bytes:
              state = {
                  "pos": self.pos.cpu(),
                  "target": self.target.cpu(),
                  "elapsed_steps": self.elapsed_steps.cpu(),
                  "rng_state": self._generator.get_state(),
              }
              buf = io.BytesIO()
              torch.save(state, buf)
              return buf.getvalue()

          def load_state(self, state_buffer: bytes) -> None:
              state = torch.load(
                  io.BytesIO(state_buffer), map_location="cpu", weights_only=True
              )
              self.pos = state["pos"].to(self.device)
              self.target = state["target"].to(self.device)
              self.elapsed_steps = state["elapsed_steps"].to(self.device)
              self._generator.set_state(state["rng_state"])

如果模拟器需要在步进前转换 policy 动作块，在环境类上重写 ``prepare_actions(raw_chunk_actions, context)``；省略时直接接收原始 NumPy 数组：

.. code-block:: python

   import numpy as np

   from rlinf.envs import ActionContext


   class PointReachEnv(VectorEnv):
       ...

       @staticmethod
       def prepare_actions(raw_chunk_actions, context: ActionContext):
           actions = ActionContext.to_numpy(raw_chunk_actions)
           return np.clip(actions * context.action_scale, -1.0, 1.0)

调用流程
~~~~~~~~

1. RLinf 根据 ``env_type`` 解析注册的环境类，为每个流水线阶段创建一份批量实例（例如用 ``num_envs=[32, 32]`` 在同一 GPU 服务进程内托管两段各 32 路并行环境）并分配独立的 ``seed_offset``。
2. Rollout 阶段，``EnvWorker`` 驱动环境重置与步进（动作块 policy 调用 ``chunk_step``\ ），服务端会在步进前直接调用环境的 ``prepare_actions``。
3. 开启显存卸载后，RLinf 会在 rollout 与参数更新交替时调用 ``get_state`` 与 ``load_state``。

注册与运行
----------

按使用方式选择最合适的接入层级：

.. list-table::
   :header-rows: 1
   :widths: 26 36 38

   * - 接入方式
     - 配置方法
     - 适用场景
   * - 独立 Python 库调用
     - 直接将类传入 ``EnvServer(MyEnv)``
     - 快速验证或自定义评测脚本
   * - 仓库外插件注册（无需 fork）
     - ``@register_env`` 配合 ``RLINF_EXT_MODULE`` 或 ``rlinf.envs`` 入口点
     - 在独立代码库中维护自己的 Env
   * - 隔离目录安装
     - 提供 ``manifest.yaml`` 并运行 ``rlinf env install``
     - 依赖冲突，需要独立 ``--dir`` 虚拟环境
   * - 仓库内置模拟器
     - 在 ``rlinf/envs/builtins.py`` 的 ``BuiltinEnvCatalog`` 中登记 ``EnvManifest``
     - 向 RLinf 主仓库贡献新模拟器

仓库外注册
~~~~~~~~~~

用 ``@register_env`` 声明环境名称与模式：单实例任务用 ``EnvMode.SESSION``，批量模拟器（含 ``BatchVectorEnv`` 封装）用 ``EnvMode.VECTOR``。需要为每次任务会话隔离工作区时，再传入 ``sandbox`` 参数（见 :doc:`../guides/env_server`\ ）：

.. code-block:: python

   from rlinf.envs import EnvMode, register_env


   @register_env("grid_goal", mode=EnvMode.SESSION)
   class GridGoalEnv(Env):
       ...

   @register_env("point_reach", mode=EnvMode.VECTOR)
   class PointReachEnv(VectorEnv):
       ...

Ray worker 运行在独立进程中，用以下任意一种方式让各进程发现你的环境：

- 设置环境变量 ``RLINF_EXT_MODULE=my_pkg.rlinf_ext``，并在模块中定义 ``register()`` 函数。
- 在包的 ``pyproject.toml`` 中声明 ``[project.entry-points."rlinf.envs"]`` 入口点。
- 在项目目录中编写 ``manifest.yaml``，再运行 ``rlinf env install ./my_env --dir ./.rlinf`` 安装：

  .. code-block:: yaml

     name: grid_goal
     mode: session
     loader: "my_pkg.grid_env:GridGoalEnv"
     deps:
       - "numpy>=1.26"
     verify_import: "my_pkg.grid_env"

仓库内置模拟器注册
~~~~~~~~~~~~~~~~~~

向 RLinf 仓库内新增模拟器时，将代码放在 ``rlinf/envs/sim/<name>/`` 下，并在 ``rlinf/envs/builtins.py`` 的 ``BuiltinEnvCatalog`` 中添加导入方法与 ``EnvManifest`` 条目。用 ``LazyEnvLoader`` 包装延迟导入，只在选中该环境时加载可选依赖：

.. code-block:: python

   # rlinf/envs/builtins.py
   class BuiltinEnvCatalog:
       @staticmethod
       def load_point_reach(_env_cfg=None):
           from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

           return PointReachEnv

   # 在 BuiltinEnvCatalog.build_manifests() 中登记
   "point_reach": EnvManifest.embodied(
       "point_reach",
       loader=LazyEnvLoader(cls.load_point_reach),
   ),

内部封装了 ``BatchVectorEnv`` 或自行管理子进程的内置模拟器，在 ``EnvManifest.embodied(...)`` 中传入 ``manages_subprocesses=True``，让 ``EnvServer`` 直接透传 ``process`` 配置而不二次嵌套子进程。

配置与启动
~~~~~~~~~~

编写静态 Hydra 环境配置文件（例如 ``examples/embodiment/config/env/point_reach.yaml``），再在训练配置或命令行中引用：

.. code-block:: yaml

   env_type: point_reach
   total_num_envs: 8
   group_size: 4
   max_episode_steps: 50
   seed: 42
   auto_reset: true
   ignore_terminations: false

   video_cfg:
     save_video: false
     video_base_dir: ${runner.logger.log_path}/video/train

随后运行 ``rlinf train <your_config.yaml>`` 启动训练，或用 ``rlinf env serve`` 拉起常驻环境服务（隔离目录安装与集群常驻部署见 :doc:`../guides/env_server`\ ）。

连接外部 OpenEnv 服务
---------------------

如果目标环境已经作为外部 OpenEnv HTTP 服务运行（含 MCP 工具接口），可以直接用 ``OpenEnvAdapter`` 连接，或把包含 ``openenv.yaml`` 的目录交给 ``rlinf env install`` 安装（见 :doc:`../guides/env_server`\ ）：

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

本地 CPU 验证
-------------

启动完整 Ray 任务前，先在本地 CPU 上跑通接口检查：

.. tab-set::

   .. tab-item:: 单实例 Env

      无需 GPU、PyTorch 或 Ray，直接验证服务启动、公开方法转发与状态分叉：

      .. code-block:: bash

         python3 -c '
         import asyncio
         from rlinf.envs import Env, EnvServer

         class GridGoalEnv(Env):
             def __init__(self): self.pos, self.goal = 0, 5
             def reset(self, *, seed=None, options=None):
                 self.pos = int(seed or 0); return {"pos": self.pos}, {}
             def step(self, action):
                 self.pos += int(action)
                 done = self.pos >= self.goal
                 return {"pos": self.pos}, float(done), done, False, {}
             def set_goal(self, goal: int) -> int:
                 self.goal = int(goal); return self.goal

         async def main():
             async with EnvServer(GridGoalEnv, num_envs=4) as srv:
                 async with srv.client() as c:
                     obs, _ = await c.reset(seed=1)
                     assert obs == {"pos": 1} and await c.set_goal(10) == 10
                     b0, b1 = await c.fork(2)
                     o0, *_ = await b0.step(2)
                     o1, *_ = await b1.step(9)
                     assert o0 == {"pos": 3} and o1 == {"pos": 10}
                     await b0.close(); await b1.close()
             print("Single-instance env check passed")

         asyncio.run(main())
         '

   .. tab-item:: 多进程 BatchVectorEnv

      在 CPU 上验证多进程并行步进、单实例索引、子集调用与 ``per_env`` 参数分发：

      .. code-block:: bash

         python3 -c '
         from rlinf.envs import BatchVectorEnv, Env, ProcessConfig, per_env

         class GridGoalEnv(Env):
             def __init__(self): self.pos, self.goal = 0, 5
             def reset(self, *, seed=None, options=None):
                 self.pos = int(seed or 0); return {"pos": self.pos}, {}
             def step(self, action):
                 self.pos += int(action)
                 done = self.pos >= self.goal
                 return {"pos": self.pos}, float(done), done, False, {}
             def set_goal(self, goal: int) -> int:
                 self.goal = int(goal); return self.goal

         with BatchVectorEnv(GridGoalEnv, num_envs=3, process=ProcessConfig(num_threads=1)) as vec:
             obs, _ = vec.reset(seed=0)
             assert obs["pos"] == [0, 1, 2]
             assert vec[0].set_goal(10) == 10
             assert vec.on([1, 2]).set_goal(per_env([6, 7])) == [6, 7]
             obs, rewards, term, trunc, _ = vec.step([1, 5, 5])
             assert obs["pos"] == [1, 6, 7] and term == [False, True, True]
         print("BatchVectorEnv check passed")
         '

   .. tab-item:: 批量模拟器 Env

      直接在 CPU 上校验 ``reset``、``step`` 以及返回张量的形状与数据类型：

      .. code-block:: bash

         python3 -c '
         from types import SimpleNamespace
         import torch
         from rlinf.envs import VectorEnv

         class PointReachEnv(VectorEnv):
             def __init__(self, cfg, num_envs, seed_offset=0, total_num_processes=1, worker_info=None):
                 self.num_envs = num_envs
                 self.max_episode_steps = cfg.max_episode_steps
                 self.device = torch.device("cpu")
                 self._gen = torch.Generator(device=self.device).manual_seed(cfg.seed + seed_offset)
                 self.pos = torch.zeros(num_envs, 2)
                 self.target = torch.zeros(num_envs, 2)
                 self.steps = torch.zeros(num_envs, dtype=torch.long)
             def reset(self, *, seed=None, options=None, env_ids=None):
                 if seed is not None: self._gen.manual_seed(seed)
                 self.pos.zero_()
                 self.target = torch.rand(self.num_envs, 2, generator=self._gen) * 2.0 - 1.0
                 self.steps.zero_()
                 return {"states": torch.cat([self.pos, self.target], dim=-1)}, {}
             def step(self, actions):
                 self.pos = self.pos + 0.1 * torch.as_tensor(actions, dtype=torch.float32).clamp(-1.0, 1.0)
                 self.steps += 1
                 dist = torch.linalg.norm(self.pos - self.target, dim=-1)
                 done = dist < 0.05
                 trunc = self.steps >= self.max_episode_steps
                 return {"states": torch.cat([self.pos, self.target], dim=-1)}, -dist, done, trunc, {"success": done}

         cfg = SimpleNamespace(seed=42, max_episode_steps=50)
         env = PointReachEnv(cfg, num_envs=8)
         obs, info = env.reset(seed=42)
         assert obs["states"].shape == (8, 4) and info == {}
         next_obs, reward, term, trunc, info = env.step(torch.zeros(8, 2))
         assert next_obs["states"].shape == (8, 4)
         assert reward.shape == (8,) and term.dtype == torch.bool and trunc.dtype == torch.bool
         print("Batched simulator env check passed")
         '

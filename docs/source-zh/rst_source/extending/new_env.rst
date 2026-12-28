新增 Env
========

本页介绍如何向 RLinf 接入自定义 Python 任务、多进程 CPU 模拟器、原生批量 GPU 模拟器或外部 OpenEnv 服务，使训练脚本与 Hydra 配置能够通过 ``EnvServer`` 和 ``EnvClient`` 统一驱动。RLinf 中所有环境都只需继承两个核心基类之一——单实例场景使用 ``Env``，批量场景使用 ``VectorEnv``——并且无需 Fork 仓库即可从独立项目中注册并启动。

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - 环境类型
     - 对应接口或工具
     - 适用场景
   * - 单实例任务
     - ``Env``
     - 命令行、代码评测或游戏，一个对象负责一条轨迹
   * - Agent 任务（单沙箱或多沙箱）
     - ``AgentEnv`` + ``@tool``
     - 异步 Agent 任务，支持一个或多个具名沙箱、端口映射与自动 MCP 服务
   * - 单场景 CPU 模拟器
     - ``VectorEnv`` + ``BatchVectorEnv``
     - MuJoCo、LIBERO、CALVIN 等单场景 CPU 引擎，需要扩展到 ``N`` 个并行子进程
   * - 原生批量模拟器
     - ``VectorEnv``\ （或 ``gym.Env``）
     - GPU 物理引擎等单次可批量步进 ``num_envs`` 个场景的模拟器
   * - 外部 OpenEnv 服务
     - ``OpenEnvAdapter`` + ``openenv.yaml``
     - 遵循 OpenEnv 协议的已有 HTTP 或 MCP 服务
   * - 真机机器人与任务
     - 参见 :doc:`new_robot` 与 :doc:`new_task`
     - 接入真实机器人硬件或在支持的机器人上新增任务

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_dev_paths_zh.svg
   :align: center
   :width: 100%
   :alt: 新增 Env 的四条开发路径全部汇入统一的 EnvRegistry、EnvServer 与 EnvClient 运行时

   新增 Env 的四条路径，最终统一接入同一套注册表与服务运行时。

单实例 Env
----------

如果一个环境对象只推进一条轨迹（如 Agent、代码评测或轻量 Python 任务），从 ``Env`` 基类开始即可。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - 方法
     - 是否必需
     - 作用
   * - ``reset(*, seed, options)``
     - 是
     - 重置轨迹状态，返回 ``(obs, info)``。
   * - ``step(action)``
     - 是
     - 执行一步交互，返回 ``(obs, reward, terminated, truncated, info)``。
   * - ``chunk_step(actions)``
     - 可选
     - 在单次请求中连续执行动作序列（或至少一维的数组、张量），遇到终止或截断时提前结束（默认循环调用 ``step``）。
   * - ``on_release()``
     - 可选
     - 客户端释放常驻实例但保留环境时，执行轻量轨迹清理（仅服务端本地调用，不通过 RPC 暴露）。
   * - ``SandboxedEnv``
     - 可选
     - 需要沙箱执行不可信命令或读写工作区文件时改继承 ``SandboxedEnv``，``self.sandbox`` 会在 ``__init__`` 前自动绑定。
   * - ``evaluate(sample)``
     - 可选
     - 评测当前轨迹结果，返回浮点数或 ``EvalResult``。
   * - ``get_state()`` / ``load_state()``
     - 可选
     - 保存与恢复环境状态，用于分支采样（``fork``）或子进程重启显存卸载。
   * - ``static_spec(cfg)``
     - 可选
     - 返回静态元信息（如接口 schema，或用于按 ``group_id`` 固定分片路由的 ``{"group_pinned": True}``），供客户端在首次 ``reset`` 前读取。
   * - 自定义公开方法
     - 可选
     - 所有公开的 ``def`` 或 ``async def`` 方法都会自动暴露在 ``EnvClient`` 上。

常规 Python 环境
~~~~~~~~~~~~~~~~

继承 ``Env``，实现 ``reset`` 与 ``step``，并按需添加辅助方法（如 ``set_goal``）供客户端直接调用：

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

由于该环境直接继承 ``Env``\ （托管模式），``EnvServer`` 默认在进程内直接运行它。若需要将每个实例放进独立子进程（应对线程不安全的 C++/OpenGL 引擎、限制 CPU 线程数或绑定核心），无需修改环境类，启动时挂载 ``ProcessSandbox`` 即可：

.. code-block:: python

   from rlinf.envs import EnvServer, ProcessSandbox

   server = EnvServer(
       GridGoalEnv,
       num_envs=4,
       sandbox=ProcessSandbox(num_threads=2),
   )

结合沙箱运行不可信代码（注入模式）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Agent 需要执行不可信命令或编辑文件时（如代码评测或 SWE-bench），继承 ``SandboxedEnv`` 即可。服务端会为每个活跃实例启动隔离沙箱（例如 ``NonoSandbox``、``BwrapSandbox`` 或 ``ContainerSandbox``），并在初始化前自动绑定 ``self.sandbox``。评测逻辑与隐藏测试集保留在可信的服务端侧，沙箱内的命令无法访问或篡改它们：

.. code-block:: python

   from rlinf.envs import EvalResult, SandboxedEnv


   class CodeCheckEnv(SandboxedEnv):
       def __init__(self) -> None:
           self.expected = "42"

       async def reset(self, *, seed=None, options=None):
           await self.sandbox.reset()
           self.expected = str((options or {}).get("expected", "42"))
           return {"prompt": f"Write solve.py printing {self.expected}"}, {}

       async def step(self, action: dict):
           if "write_file" in action:
               path, content = action["write_file"]
               await self.sandbox.put_file(path, content.encode())
               return {"written": path}, 0.0, False, False, {}
           res = await self.sandbox.exec(action["command"], timeout_s=10.0)
           return {"stdout": res.stdout, "exit_code": res.exit_code}, 0.0, False, res.timed_out, {}

       async def evaluate(self, sample=None) -> EvalResult:
           res = await self.sandbox.exec(["python3", "solve.py"], timeout_s=10.0)
           passed = res.exit_code == 0 and res.stdout.strip() == self.expected
           return EvalResult(reward=1.0 if passed else 0.0, success=passed)

       def get_state(self) -> dict:
           return {"expected": self.expected}

       def load_state(self, state: dict) -> None:
           self.expected = str(state["expected"])

同时实现 ``get_state`` 与 ``load_state`` 后，客户端调用 ``client.fork(n)`` 时即可将写时复制的工作区克隆与 Python 侧状态一并分叉。内置的 ``ShellEnv``\ （注册名 ``"shell"``）正是按照这一模式实现的开箱即用命令环境。

Agent Env（多沙箱与 MCP 工具）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

编写异步 Agent 任务（如 Code RLVR、SWE-bench 或多服务应用任务）时，继承 ``AgentEnv``。无论绑定一个还是多个沙箱，都通过 ``self.sandboxes`` 按角色访问，按需设置 ``required_sandboxes`` 校验角色名，并用 ``@tool`` 标记供 Agent 调用的工具：

.. code-block:: python

   from rlinf.envs import AgentEnv, EvalResult, tool


   class AppDbAgentEnv(AgentEnv):
       required_sandboxes = ("app", "db")

       async def setup(self, sample: dict) -> str:
           db_addr = self.endpoints["db"].get("pg", "")
           await self.sandboxes["app"].put_file("db.txt", db_addr.encode())
           return str(sample.get("prompt", "Fix the API endpoint."))

       @tool
       async def run_app_cmd(self, command: str) -> str:
           """Run a shell command inside the app sandbox."""
           res = await self.sandboxes["app"].exec(command, timeout_s=30.0)
           return res.stdout

       async def evaluate(self, sample: dict | None = None) -> EvalResult:
           res = await self.sandboxes["app"].exec(["python3", "check.py"], timeout_s=60.0)
           passed = res.exit_code == 0
           return EvalResult(reward=1.0 if passed else 0.0, success=passed)

``EnvServer`` 会一次性分配全部沙箱（任一角色启动失败则回滚），并在同一服务地址上通过 MCP Streamable HTTP 暴露 ``@tool`` 方法。客户端在命令和文件接口中传入 ``sandbox="<角色名>"`` 指定目标沙箱，用 ``env.endpoints`` 读取映射端口，用 ``env.mcp_url`` 获取 MCP 地址。

普通 ``Env`` 子类同样可以使用 ``@tool``，并支持附加 MCP 的 ``annotations`` 与 ``output_schema`` 元数据。

如果工具集在运行时动态变化或来自外部工具包，重写 ``list_tools()`` 与 ``call_tool()`` 即可。需要返回图像或结构化 JSON 时，直接返回 ``MCPToolResult``\ （例如 ``MCPToolResult.image(...)``）。

在 ``MultiAgentLoopWorker`` 子类中调用 ``self.open_env()`` 即可直连 runner 管理的环境服务；丢弃分组时，服务端会自动取消该分组的沙箱。

调用流程
~~~~~~~~

1. ``EnvServer`` 托管 ``num_envs`` 个单实例环境，并通过 HTTP 暴露类上的公开方法。
2. 服务端根据环境类继承 ``SandboxedEnv``、``AgentEnv`` 还是普通 ``Env``，自动选择注入单个沙箱、注入具名沙箱，或将整个实例托管进 ``ProcessSandbox``。
3. ``EnvClient`` 连接后独占一个实例（或用 ``client[i]`` 指定索引），直接调用 ``reset``、``step``、``evaluate`` 及自定义方法。
4. 关闭或释放客户端后，实例会立即归还供后续轨迹复用：常驻实例自动调用 ``on_release`` 清理状态（失败则淘汰该实例，已卸载的 ``ProcessSandbox`` 实例保持卸载不重启），健康且可复用的沙箱同步回收到预热池。

多进程 CPU Env（BatchVectorEnv）
--------------------------------

``BatchVectorEnv`` 是继承自 ``VectorEnv`` 的公共工具类，通过本地共享内存 IPC 将单场景 CPU 模拟器扩展到 ``N`` 个并行子进程。每个子进程都拥有独立的主线程用于 OpenGL/EGL 渲染，不受 Python GIL 限制，并直接应用 ``ProcessConfig`` 调优参数。

核心接口
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 接口
     - 作用
   * - ``BatchVectorEnv(env_fns, ...)``
     - 支持传入单个工厂函数配合 ``num_envs=N``，或直接传入 ``N`` 个工厂列表；可传 ``process=ProcessConfig(...)``，并配合 ``worker_offset``、``total_local_workers`` 与 ``render_api``\ （``"opengl"`` 或 ``"vulkan"``）自动应用线程限制、NUMA 绑核与软件渲染配置（传入 ``in_process=True`` 可单进程调试）。
   * - ``reset`` / ``step`` / ``chunk_step``
     - 并行调度全部或 ``env_ids`` 指定的子进程，自动堆叠同构的 NumPy 数组、PyTorch 张量或嵌套字典。
   * - ``vec[i].method(...)``
     - 单独调用第 ``i`` 个子进程的方法并直接返回其结果。
   * - ``vec.on(ids).method(...)``
     - 按顺序仅在指定的子进程索引 ``ids`` 上调用方法。
   * - ``per_env(values)``
     - 在 ``call(...)``、``on(ids)`` 或广播调用中，将参数列表按环境一一分发。
   * - ``offload()`` / ``onload()``
     - 开启 ``offload="process_respawn"`` 时，通过 ``get_state() -> bytes`` 保存各子进程状态后结束进程释放内存，恢复时再重新拉起并调用 ``load_state(...)``。

实现示例
~~~~~~~~

在本地脚本中并行化单实例 ``Env`` 时，直接传给 ``BatchVectorEnv`` 即可：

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

如果需要把单场景 CPU 模拟器接入 Hydra 训练配置，在标准 ``VectorEnv`` 子类中组合 ``BatchVectorEnv``，并透传 ``ProcessConfig.from_cfg(cfg)``，这样 YAML 里的 ``process`` 选项会自动生效：

.. code-block:: python

   import torch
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
           obs, rewards, terminated, truncated, info = self.env.step(actions)
           return (
               obs,
               torch.as_tensor(rewards, dtype=torch.float32),
               torch.as_tensor(terminated, dtype=torch.bool),
               torch.as_tensor(truncated, dtype=torch.bool),
               info,
           )

       def close(self) -> None:
           self.env.close()

调用流程
~~~~~~~~

1. ``EnvServer`` 将外层封装类视为普通 ``VectorEnv``，默认直接运行在服务端进程内。
2. 在封装类内部，``BatchVectorEnv`` 根据 ``HostCapabilities`` 为每个子进程解析 ``ProcessConfig``\ （多子进程池默认将数值库线程数设为 ``1``，多 NUMA 主机分配不相交本地核，缺少硬件图形接口时配置软件渲染），随后启动 ``N`` 个常驻工作子进程并建立本地共享内存 IPC。
3. 批量调用并行分发输入并汇总观测，子集调用（``vec[i]`` 与 ``vec.on(ids)``）只触达目标子进程。

原生批量模拟器 Env
------------------

当模拟器本身就能在单次调用中推进 ``num_envs`` 个并行场景（例如 ManiSkill、IsaacLab 等 GPU 物理引擎），或自带并发调度与子进程管理（如 RoboTwin、RMBench）时，直接继承 ``VectorEnv``。

在缺少硬件图形接口的主机上初始化 OpenGL 或 Vulkan 渲染前，可调用 ``ProcessConfig.apply_software_render_env("opengl" | "vulkan", ...)`` 自动配置 OSMesa 或 Mesa lavapipe、着色器缓存与 ``LP_NUM_THREADS``。在无硬件图形接口的主机上，除非通过 ``process.env_vars`` 显式固定，它会替换父环境残留的 EGL 或硬件 Vulkan ICD 默认值，同时保留用户手动设置的线程数。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - 方法或属性
     - 是否必需
     - 作用
   * - ``__init__(cfg, num_envs, ...)``
     - 是
     - 接收 Hydra 配置、``num_envs``、``seed_offset``、``total_num_processes`` 与 ``worker_info``，使用 ``cfg.seed + seed_offset`` 设置随机种子。
   * - ``reset(*, seed, options, env_ids)``
     - 是
     - 重置全部（或 ``env_ids`` 指定的）场景，返回首维为 ``num_envs`` 的 ``(obs, info)``。
   * - ``step(actions)``
     - 是
     - 执行形状为 ``[num_envs, action_dim]`` 的批量动作，返回 ``(obs, reward, terminated, truncated, info)``。
   * - ``num_envs`` 与 ``device``
     - 是
     - 声明并行场景数与张量所在设备，供 worker 批处理与 placement 调度使用。
   * - ``chunk_step(chunk_actions)``
     - 可选
     - 连续执行具身 policy 输出的多步动作块。
   * - ``prepare_actions(raw_chunk_actions, context)``
     - 可选
     - 在 ``chunk_step`` 前对 policy 原始动作块做缩放、夹爪二值化或坐标变换。
   * - ``get_state()`` / ``load_state()``
     - 可选
     - 与训练 worker 共享 GPU 时序列化并恢复模拟器状态。
   * - ``update_reset_state_ids()``
     - 可选
     - 在两次采样之间推进重置状态序列（``VectorEnv`` 默认为空实现）。

已有的 ``gym.Env`` 封装只要满足上述契约并以 ``batched=True`` 注册，同样可以直接接入。若模拟器需要独立的操作系统进程（如 IsaacLab 的 ``AppLauncher`` 或主线程渲染），环境类本身保持为普通 ``VectorEnv`` 即可，在注册或配置中指定 ``sandbox="process"`` 便由服务端托管，无需在模拟器里自建子进程。

实现示例
~~~~~~~~

下面是一个基于 ``VectorEnv`` 与 PyTorch 的 CPU 二维目标到达环境示例：

.. code-block:: python

   import numpy as np
   import torch

   from rlinf.envs import VectorEnv


   class PointReachEnv(VectorEnv):
       """运行在 CPU 上的批量二维目标到达环境。"""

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
           self.auto_reset = bool(getattr(cfg, "auto_reset", False))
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
           if env_ids is None:
               ids = torch.arange(self.num_envs, device=self.device)
           else:
               ids = torch.as_tensor(
                   env_ids, dtype=torch.long, device=self.device
               ).reshape(-1)
           self.pos[ids] = 0.0
           self.target[ids] = (
               torch.rand(len(ids), 2, generator=self._generator, device=self.device)
               * 2.0
               - 1.0
           )
           self.elapsed_steps[ids] = 0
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
           obs = self._get_obs()
           info = {"distance": dist, "success": terminated}
           if self.auto_reset:
               done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(
                   -1
               )
               if done_ids.numel() > 0:
                   info["final_observation"] = {k: v.clone() for k, v in obs.items()}
                   info["final_info"] = {
                       "episode": {
                           "success_once": terminated.clone(),
                           "episode_len": self.elapsed_steps.clone(),
                       }
                   }
                   obs, _ = self.reset(env_ids=done_ids)
           return obs, reward, terminated, truncated, info

.. dropdown:: 可选：GPU 状态卸载（``get_state`` 与 ``load_state``）

   GPU 模拟器与训练 worker 共享显存且开启 ``enable_offload: true`` 时，``EnvServer`` 会自动将环境托管到启用 ``offload="process_respawn"`` 的 ``ProcessSandbox`` 中。卸载时仅退出模拟器子进程释放显存，服务端本身保持在线。

   在环境类中实现 ``get_state`` 与 ``load_state`` 即可（首次 ``reset`` 前被调用时返回 ``None``）：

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

若需在步进前对 policy 动作块做适配，可覆写 ``prepare_actions(raw_chunk_actions, context)``；未覆写时直接接收原始 NumPy 数组：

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

1. RLinf 根据 ``env_type`` 解析注册的环境类，并为每个流水线阶段创建一个批量实例（例如 ``num_envs=[32, 32]`` 在同一 GPU 服务进程内托管两个 32 场景实例），分配互不重叠的 ``seed_offset``。
2. 若配置了托管沙箱（如 ``ProcessSandbox``）或开启了 ``enable_offload: true``，``EnvServer`` 会透明地在独立子进程内托管每个批量实例。
3. 采样期间，``EnvWorker`` 驱动 ``reset`` 与 ``step``\ （或动作块 policy 的 ``chunk_step``），并在步进前于服务端侧调用 ``prepare_actions``。
4. 在采样与参数更新切换阶段，若启用显存卸载，RLinf 会自动调用 ``get_state`` 与 ``load_state``。

注册与运行环境
--------------

根据你的使用方式选择合适的接入层级：

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - 使用方式
     - 接入方法
     - 适用场景
   * - 独立 Python 库
     - 直接传入 ``EnvServer(MyEnv)``
     - 原型验证与自定义评测脚本
   * - 仓库外插件（无需 Fork）
     - ``@register_env`` + ``RLINF_EXT_MODULE`` 或 ``rlinf.envs`` 入口点
     - 环境代码维护在独立仓库中
   * - 独立目录隔离安装
     - 编写 ``manifest.yaml`` 并执行 ``rlinf env install``
     - Python 依赖冲突，需安装到 ``--dir`` 隔离目录
   * - 内置模拟器贡献
     - 在 ``rlinf/envs/sim/<name>/__init__.py`` 中使用 ``@register_env(..., lazy=True)``
     - 向 RLinf 主仓库贡献新模拟器

仓库外注册
~~~~~~~~~~

使用 ``@register_env`` 装饰环境类即可。RLinf 会自动为 ``VectorEnv`` 子类推断 ``batched=True``，为 ``Env`` 子类推断 ``batched=False``。

需要指定默认托管或注入沙箱时，传入 ``sandbox="process"`` 或注入沙箱名（如 ``"nono"``，参见 :doc:`../guides/env_server`）：

.. code-block:: python

   from rlinf.envs import SandboxedEnv, register_env


   @register_env("grid_goal")
   class GridGoalEnv(Env):
       ...

   @register_env("code_check", sandbox="nono")
   class CodeCheckEnv(SandboxedEnv):
       ...

   @register_env("point_reach")
   class PointReachEnv(VectorEnv):
       ...

由于 Ray worker 运行在独立进程中，请任选以下方式之一让 worker 发现你的环境：

- 导出 ``RLINF_EXT_MODULE=my_pkg.rlinf_ext``，指向包含 ``register()`` 函数的模块。
- 在项目的 ``pyproject.toml`` 中声明 ``[project.entry-points."rlinf.envs"]``。
- 在项目目录中添加 ``manifest.yaml``\ （在 ``deps`` 中包含你的环境包，以便隔离虚拟环境导入），并用 ``rlinf env install ./my_env --dir ./.rlinf`` 安装：

  .. code-block:: yaml

     name: grid_goal
     loader: "my_pkg.grid_env:GridGoalEnv"
     deps:
       - "./my_env"
       - "numpy>=1.26"
     verify_import: "my_pkg.grid_env"

内置模拟器注册
~~~~~~~~~~~~~~

仓库内模拟器使用完全相同的 ``@register_env`` 装饰器，直接写在各自目录的 ``rlinf/envs/sim/<name>/__init__.py`` 中，无需修改任何中心注册文件。在延迟加载函数上加 ``batched=True, lazy=True``，即可确保可选模拟器依赖仅在真正选用时导入；仅在模拟器默认需要独立子进程（如 IsaacLab）时传入 ``sandbox="process"``：

.. code-block:: python

   # rlinf/envs/sim/point_reach/__init__.py
   from rlinf.envs import register_env


   @register_env("point_reach", batched=True, lazy=True)
   def load_point_reach(_env_cfg=None):
       from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

       return PointReachEnv

``EnvRegistry`` 会自动扫描发现 ``rlinf/envs/sim/`` 下的所有环境包。请保持 ``__init__.py`` 顶层不导入模拟器或 ``torch``，以保证轻量环境中的自动发现不受依赖限制。

配置与启动
~~~~~~~~~~

编写静态 Hydra 环境配置文件（如 ``examples/embodiment/config/env/point_reach.yaml``），并在训练配置或命令行中选用：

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

随后使用 ``rlinf train <your_config.yaml>`` 启动训练，或用 ``rlinf env serve`` 拉起常驻环境服务（隔离目录安装、沙箱配置与集群部署参见 :doc:`../guides/env_server`）。

接入 OpenEnv 服务
-----------------

若外部服务已实现 OpenEnv HTTP 协议或 MCP 工具接口，可在 Python 中直接通过 ``OpenEnvAdapter`` 连接，或把包含 ``openenv.yaml`` 的目录交给 ``rlinf env install`` 管理（参见 :doc:`../guides/env_server`）：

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

提交 Ray 任务前，建议先在本地 CPU 上验证环境接口：

.. tab-set::

   .. tab-item:: 单实例 Env

      无需 GPU、PyTorch 或 Ray，直接验证服务拉起、自定义方法转发与轨迹分叉：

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

   .. tab-item:: 注入沙箱 Env

      无需 GPU、PyTorch 或 Ray，验证 ``SandboxedEnv`` 的工作区文件写入、命令执行、评测与分叉。此本地快速验证使用 ``LocalSandbox`` 仅运行可信命令；不可信代码请改用 ``NonoSandbox``、``BwrapSandbox`` 或 ``ContainerSandbox``：

      .. code-block:: bash

         python3 -c '
         import asyncio
         from rlinf.envs import EnvServer, EvalResult, LocalSandbox, SandboxedEnv

         class CodeCheckEnv(SandboxedEnv):
             def __init__(self):
                 self.expected = "42"
             async def reset(self, *, seed=None, options=None):
                 await self.sandbox.reset()
                 self.expected = str((options or {}).get("expected", "42"))
                 return {"expected": self.expected}, {}
             async def step(self, action):
                 await self.sandbox.put_file("solve.py", action.encode())
                 return {"written": True}, 0.0, False, False, {}
             async def evaluate(self, sample=None):
                 res = await self.sandbox.exec(["python3", "solve.py"])
                 ok = res.exit_code == 0 and res.stdout.strip() == self.expected
                 return EvalResult(reward=float(ok), success=ok)
             def get_state(self): return {"expected": self.expected}
             def load_state(self, state): self.expected = state["expected"]

         async def main():
             async with EnvServer(CodeCheckEnv, num_envs=2, sandbox=LocalSandbox()) as srv:
                 async with srv.client() as c:
                     await c.reset(options={"expected": "42"})
                     await c.step("print(6 * 7)\n")
                     assert (await c.evaluate()).success is True
                     (branch,) = await c.fork(1)
                     assert (await branch.evaluate()).success is True
                     await branch.close()
             print("Injected sandbox env check passed")

         asyncio.run(main())
         '

   .. tab-item:: 多进程 BatchVectorEnv

      在 CPU 上验证多进程并行步进、按索引访问、子集调用与 ``per_env`` 参数分发：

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

      在 CPU 上直接验证 ``reset``、``step`` 以及返回张量的形状与数据类型：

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

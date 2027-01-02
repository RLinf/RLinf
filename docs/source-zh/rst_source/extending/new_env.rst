新增 Env
========

向 RLinf 接入异步 Agent 环境或批量模拟器后，训练脚本、rollout 循环和 Hydra 配置即可通过 ``EnvServer`` 与 ``EnvClient`` 统一驱动它。多数接入只需继承 ``AgentEnv``\ （Agent 与工具调用任务）或 ``VectorEnv``\ （批量具身与 RL 模拟器），无需 fork 仓库即可在外部项目中注册运行。

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - 环境类型
     - 主要基类
     - 适用场景
   * - Agent 与工具调用任务
     - ``AgentEnv`` + ``@tool``
     - 代码评测、SWE-bench、桌面/VM、模拟器工具或检索类 Agent，支持 OpenAI 工具列表、直接调用 ``call_tool()``、可选沙箱与内置 MCP 服务
   * - 批量模拟器
     - ``VectorEnv``\ （单场景 CPU 模拟器配合 ``BatchVectorEnv``）
     - 一次步进 ``num_envs`` 个场景的 GPU 物理引擎，或跨多进程并行的 CPU 模拟器
   * - 真机机器人与任务
     - 参见 :doc:`new_robot` 与 :doc:`new_task`
     - 接入真实机器人硬件或在支持的机器人上新增任务

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_dev_paths_zh.svg
   :align: center
   :width: 100%
   :alt: 新增 Env 的主要开发路径全部汇入统一的 EnvRegistry、EnvServer 与 EnvClient 运行时

   新增 Env 的核心路径，最终统一接入同一套注册表与服务运行时。

Agent Env
---------

编写 Agent 与工具调用任务时，统一从 ``AgentEnv`` 开始，涵盖需要沙箱的任务（Code RLVR、SWE-bench、桌面/VM、多服务应用）以及无沙箱或子进程托管的任务（检索 API、Python 模拟器工具集）。默认在进程内或 ``ProcessSandbox`` 中运行；需要为每条轨迹注入容器或命令沙箱时，声明 ``required_sandboxes`` 即可。

需要实现的接口
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - 方法或属性
     - 是否必需
     - 作用
   * - ``setup(sample)``
     - 是
     - 准备当前轨迹的状态（或 ``self.sandboxes`` 中的文件与服务），返回初始 prompt 或观测，支持同步或异步。
   * - ``evaluate(sample)``
     - 是
     - 在可信的服务端侧评测轨迹结果，返回浮点数或 ``EvalResult``，支持同步或异步。
   * - ``@tool`` 方法
     - 可选
     - 将同步或异步 Python 方法暴露为工具，并根据类型注解、``Annotated[T, "desc"]`` 与 docstring ``Args:`` 自动生成 JSON Schema，同时供白盒 ``env.openai_tools`` / ``env.call_tool()`` 和 MCP Streamable HTTP 使用。
   * - ``required_sandboxes`` / ``sandbox_mode``
     - 可选
     - 声明要注入的沙箱角色名（如 ``("app", "db")``，自动启用 ``SandboxMode.INJECT``），或显式指定 ``sandbox_mode``\ （``HOST``、``INJECT`` 或 ``NONE``）。
   * - ``max_clients``
     - 可选
     - ``AgentEnv`` 默认设为 ``None``，允许并发 rollout 共享同一个托管实例（如检索或无状态代码工具）；需要按轨迹独占状态或沙箱的环境设为 ``max_clients = 1``，以启用独占隔离、预热池与 ``fork(n)``。
   * - ``list_tools()`` / ``call_tool()``
     - 可选
     - 重写后可暴露动态或外部工具包，并返回多模态 ``ToolResult``。
   * - ``get_state()`` / ``load_state()``
     - 可选
     - 保存与恢复 Python 侧轨迹状态，供客户端通过 ``fork(n)`` 分叉。

实现示例
~~~~~~~~

继承 ``AgentEnv``，需要注入沙箱时声明 ``required_sandboxes``\ （检索 API 或 ``ProcessSandbox`` 托管的模拟器可直接省略），并用 ``@tool`` 标记工具方法：

.. code-block:: python

   from typing import Annotated

   from rlinf.envs import AgentEnv, EvalResult, tool


   class AppDbAgentEnv(AgentEnv):
       max_clients = 1
       required_sandboxes = ("app", "db")

       async def setup(self, sample: dict) -> str:
           db_addr = self.endpoints["db"].get("pg", "")
           await self.sandboxes["app"].put_file("db.txt", db_addr.encode())
           return str(sample.get("prompt", "Fix the API endpoint."))

       @tool(annotations={"readOnlyHint": False})
       async def run_app_cmd(
           self, command: Annotated[str, "Shell command to run inside the app sandbox"]
       ) -> str:
           """Run a shell command inside the app sandbox."""
           res = await self.sandboxes["app"].exec(command, timeout_s=30.0)
           return res.stdout

       async def evaluate(self, sample: dict | None = None) -> EvalResult:
           res = await self.sandboxes["app"].exec(["python3", "check.py"], timeout_s=60.0)
           passed = res.exit_code == 0
           return EvalResult(reward=1.0 if passed else 0.0, success=passed)

``EnvServer`` 会一次性分配全部沙箱角色（任一角色启动失败则回滚），在 ``env.openai_tools`` 中提供 OpenAI 格式工具列表，并在同一服务地址的 ``env.mcp_url`` 上暴露 MCP 工具。

从 AgentLoopWorker 连接
~~~~~~~~~~~~~~~~~~~~~~~

Agent runner 会按 YAML 配置自动启停环境服务。在 ``AgentLoopWorker`` 子类中调用 ``self.open_env()`` 获取该轨迹的独占连接（异构 ``env.train.envs.<name>`` 配置下传入 ``env_name=...``）；丢弃 rollout 分组后，服务端会自动取消该分组正在运行的实例：

.. code-block:: python

   async with self.open_env() as env:
       obs, _ = await env.reset(options=sample, timeout_s=300.0)
       # 白盒 Agent：将 env.openai_tools 传给 apply_chat_template(tools=...)，
       # 解析出工具调用后通过 call_env_tools() 或 env.call_tool() 执行：
       prompt_ids = self.tokenizer.apply_chat_template(
           [{"role": "user", "content": str(obs)}],
           tools=env.openai_tools,
           add_generation_prompt=True,
           tokenize=True,
           return_dict=False,
       )
       tool_msgs = await self.call_env_tools(env, tool_requests)
       # 黑盒 MCP Agent：直接把 env.mcp_url 交给外部 MCP 客户端。
       result = await env.evaluate(sample=sample, timeout_s=120.0)

调用流程
~~~~~~~~

1. ``EnvServer`` 为当前客户端分配环境实例（以及配置的沙箱并等待就绪探针通过），并将映射端口写入 ``env.endpoints``。
2. ``reset(options=sample)`` 执行 ``setup(sample)``，并刷新 ``env.openai_tools``、``env.tools`` 与 ``env.mcp_url``。
3. 交互期间，白盒 Agent 通过二进制 RPC 调用 ``env.call_tool()``\ （或 ``self.call_env_tools()``），黑盒 MCP 客户端访问 ``POST /mcp/{client_id}``，评测逻辑始终留在可信服务端。
4. 退出客户端上下文（或丢弃 rollout 分组）后，服务端中止该客户端残留调用；对于独占环境（``max_clients = 1``），同时销毁用过的服务容器并将干净实例回收到预热池，共享环境（``max_clients = None``）则保持实例常驻供其他客户端继续复用。

.. dropdown:: 动态工具与多模态结果（``list_tools``、``call_tool`` 与 ``ToolResult``）

   任意 ``AgentEnv`` 或 ``Env`` 都可以暴露动态工具。工具集在运行时变化或需要包装外部工具包时，重写 ``list_tools()`` 与 ``call_tool()``。

   已有 OpenAI 工具字典可用 ``ToolSpec.from_openai_dict`` 转换；需要返回图像或结构化 JSON 时直接返回 ``ToolResult``：

   .. code-block:: python

      from rlinf.envs import AgentEnv, ToolResult, ToolSpec


      class CameraToolkitEnv(AgentEnv):
          def setup(self, sample: dict) -> dict:
              return {"status": "ready", "task": sample.get("task", "")}

          def list_tools(self) -> tuple[ToolSpec, ...]:
              return (
                  ToolSpec(
                      name="capture_rgb",
                      description="Capture the current wrist camera frame.",
                      input_schema={"type": "object", "properties": {}},
                      annotations={"readOnlyHint": True},
                  ),
              )

          def call_tool(self, name: str, arguments: dict | str | None = None) -> ToolResult:
              png_bytes = b""  # 相机采集的 PNG 字节流
              return ToolResult.image(
                  png_bytes,
                  mime_type="image/png",
                  text="Wrist frame captured.",
                  structured_content={"camera": "wrist"},
              )

          def evaluate(self, sample: dict | None = None) -> float:
              return 1.0

.. dropdown:: 普通单实例 ``Env``\ （无沙箱或 ``ProcessSandbox`` 托管）

   编写无需注入命令沙箱的轻量 Python 任务或单场景环境时，继承 ``Env`` 并实现 ``reset`` 与 ``step`` 即可。

   可选钩子包括动作块步进（``chunk_step``）、轨迹评测（``evaluate``）、状态快照（``get_state`` / ``load_state``）与常驻清理（``on_release``）。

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

   普通 ``Env`` 默认在服务端进程内运行；需要进程隔离或线程数限制时，启动时挂载 ``ProcessSandbox`` 即可，无需改动环境代码：

   .. code-block:: python

      from rlinf.envs import EnvServer, ProcessSandbox

      server = EnvServer(
          GridGoalEnv,
          num_envs=4,
          sandbox=ProcessSandbox(num_threads=2),
      )

.. dropdown:: 单沙箱 ``SandboxedEnv``\ （自定义 ``reset`` / ``step`` 循环）

   需要单个注入沙箱 ``self.sandbox`` 并自行控制重置与步进逻辑时（如内置 ``ShellEnv``），继承 ``SandboxedEnv``：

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

   同时实现 ``get_state`` 与 ``load_state`` 后，客户端调用 ``client.fork(n)`` 可将写时复制的工作区克隆与 Python 状态一并分叉。

.. dropdown:: 外部 OpenEnv 服务（``OpenEnvAdapter``）

   若外部服务已实现 OpenEnv HTTP 或 MCP 协议，可在 Python 中直接通过 ``OpenEnvAdapter`` 连接，或把包含 ``openenv.yaml`` 的目录交给 ``rlinf env install`` 安装（参见 :doc:`../guides/env_server`）：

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

Vector Env
----------

需要单次推进 ``num_envs`` 个并行场景的具身或 RL 模拟器，统一继承 ``VectorEnv``。这既适用于 ManiSkill、IsaacLab 等原生 GPU 批量引擎，也适用于通过 ``BatchVectorEnv`` 在多进程中并行化的单场景 CPU 模拟器。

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

已有的 ``gym.Env`` 封装满足上述契约并以 ``batched=True`` 注册后也可直接接入。若批量模拟器需要独立进程（如 IsaacLab 的 ``AppLauncher`` 或主线程渲染），保持类本身为普通 ``VectorEnv``，在注册或配置中指定 ``sandbox="process"`` 即可。

实现示例
~~~~~~~~

下面是一个基于 ``VectorEnv`` 与 PyTorch 的二维目标到达环境示例：

.. code-block:: python

   import numpy as np
   import torch

   from rlinf.envs import ActionContext, VectorEnv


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

       @staticmethod
       def prepare_actions(raw_chunk_actions, context: ActionContext):
           actions = ActionContext.to_numpy(raw_chunk_actions)
           return np.clip(actions * context.action_scale, -1.0, 1.0)

用 BatchVectorEnv 并行化 CPU 模拟器
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

将单场景 CPU 模拟器（如 MuJoCo、LIBERO、CALVIN）封装成 ``VectorEnv`` 时，直接组合内置工具 ``BatchVectorEnv`` 即可，无需手写多进程代码。它会通过本地共享内存 IPC 启动 ``N`` 个独立子进程（每个子进程拥有独立主线程供 OpenGL/EGL 渲染），并用 ``ProcessConfig.from_cfg(cfg)`` 透传 Hydra 的 ``process`` 配置：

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

1. RLinf 根据 ``env_type`` 解析注册的环境类，为每个流水线阶段创建一个批量实例并分配独立的 ``seed_offset``。
2. 若配置了 ``enable_offload: true`` 或 ``sandbox="process"``，``EnvServer`` 会在独立子进程中托管每个批量实例；使用 ``BatchVectorEnv`` 封装的 CPU 模拟器则在进程内自行管理多进程池。
3. rollout 期间，``EnvWorker`` 调用 ``reset``、``step`` 或 ``chunk_step``，并在步进前在服务端执行 ``prepare_actions``。
4. 在 rollout 与 actor 更新切换时，若启用显存卸载，RLinf 会自动调用 ``get_state`` 与 ``load_state``。

.. dropdown:: 可选：GPU 状态卸载（``get_state`` 与 ``load_state``）

   GPU 模拟器与训练 worker 共享显存且开启 ``enable_offload: true`` 时，``EnvServer`` 会将环境托管到启用 ``offload="process_respawn"`` 的 ``ProcessSandbox`` 中。卸载时退出子进程释放显存，服务端保持在线：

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

.. dropdown:: 直接使用 ``BatchVectorEnv``\ （按索引访问、子集调用与 ``per_env``）

   在本地脚本中也可以直接驱动 ``BatchVectorEnv``，支持按索引调用（``vec[i]``）、子集调用（``vec.on(ids)``）与参数一一分发（``per_env``）：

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

   传入 ``in_process=True`` 可在单进程内调试；设置 ``render_api``\ （OpenGL 或 Vulkan）与 ``worker_offset`` 可自动应用线程上限、NUMA 绑核与软件渲染。在无硬件图形接口的主机上初始化独立模拟器渲染前，可先调用 ``ProcessConfig.apply_software_render_env("opengl")``\ （或 ``"vulkan"``）。

注册与运行环境
--------------

根据使用方式选择合适的接入层级：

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

使用 ``@register_env`` 装饰环境类即可，RLinf 会按基类（``VectorEnv`` 或 ``AgentEnv``）自动推断是否为批量环境：

.. code-block:: python

   from rlinf.envs import AgentEnv, VectorEnv, register_env


   @register_env("app_db_agent", sandbox={"app": "container", "db": "container"})
   class AppDbAgentEnv(AgentEnv):
       ...

   @register_env("point_reach")
   class PointReachEnv(VectorEnv):
       ...

由于 Ray worker 运行在独立进程中，任选以下方式之一让 worker 发现自定义环境：

- 导出 ``RLINF_EXT_MODULE=my_pkg.rlinf_ext``，指向包含 ``register()`` 函数的模块。
- 在项目的 ``pyproject.toml`` 中声明 ``[project.entry-points."rlinf.envs"]``。
- 在项目目录中添加 ``manifest.yaml``\ （在 ``deps`` 中列出环境包，以便隔离虚拟环境导入），并用 ``rlinf env install ./my_env --dir ./.rlinf`` 安装：

  .. code-block:: yaml

     name: app_db_agent
     loader: "my_pkg.app_db_env:AppDbAgentEnv"
     sandbox: {app: container, db: container}
     deps:
       - "./my_env"
     verify_import: "my_pkg.app_db_env"

内置模拟器注册
~~~~~~~~~~~~~~

仓库内模拟器使用相同的 ``@register_env`` 装饰器，写在各自目录的 ``rlinf/envs/sim/<name>/__init__.py`` 中。在延迟加载函数上加 ``batched=True, lazy=True``，确保可选模拟器依赖仅在选用时导入：

.. code-block:: python

   # rlinf/envs/sim/point_reach/__init__.py
   from rlinf.envs import register_env


   @register_env("point_reach", batched=True, lazy=True)
   def load_point_reach(_env_cfg=None):
       from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

       return PointReachEnv

``EnvRegistry`` 会自动扫描发现 ``rlinf/envs/sim/`` 下的环境包。请保持 ``__init__.py`` 顶层不导入模拟器或 ``torch``。

延迟注册共享 ``AgentEnv`` 时，需同时传入 ``max_clients=None`` 与 ``lazy=True``，让清单与类属性在加载前保持一致。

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

随后使用 ``rlinf train <your_config.yaml>`` 启动训练，或用 ``rlinf env serve`` 启动常驻环境服务（沙箱配置、就绪探针与集群部署参见 :doc:`../guides/env_server`）。

本地 CPU 验证
-------------

提交 Ray 任务前，先在本地 CPU 上验证环境接口：

.. tab-set::

   .. tab-item:: Agent Env

      无需 GPU、PyTorch 或 Ray，直接验证 ``AgentEnv`` 沙箱注入、``@tool`` 发现、MCP 地址暴露与评测逻辑（此处用 ``LocalSandbox`` 仅运行本地可信命令；执行不可信代码请改用隔离沙箱）：

      .. code-block:: bash

         python3 -c '
         import asyncio
         from rlinf.envs import AgentEnv, EnvServer, EvalResult, LocalSandbox, tool

         class DemoAgentEnv(AgentEnv):
             max_clients = 1
             required_sandboxes = ("app",)
             async def setup(self, sample):
                 return str(sample.get("prompt", "write solve.py"))
             @tool
             async def write_file(self, path: str, content: str) -> str:
                 """Write a file in the app sandbox."""
                 await self.sandboxes["app"].put_file(path, content.encode())
                 return f"wrote {path}"
             async def evaluate(self, sample=None):
                 res = await self.sandboxes["app"].exec(["python3", "solve.py"])
                 ok = res.exit_code == 0 and res.stdout.strip() == "42"
                 return EvalResult(reward=float(ok), success=ok)

         async def main():
             async with EnvServer(DemoAgentEnv, num_envs=2, sandbox={"app": LocalSandbox()}) as srv:
                 async with srv.client() as env:
                     await env.reset(options={"prompt": "print 42"})
                     assert env.mcp_url and [t["name"] for t in env.tools] == ["write_file"]
                     await env.step({"tool": "write_file", "arguments": {"path": "solve.py", "content": "print(6 * 7)\n"}})
                     assert (await env.evaluate()).success is True
             print("Agent env check passed")

         asyncio.run(main())
         '

   .. tab-item:: Vector Env

      在 CPU 上直接验证 ``VectorEnv`` 的输出张量形状与数据类型（也可替换为自定义的 ``BatchVectorEnv`` 封装类）：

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
         print("Vector env check passed")
         '

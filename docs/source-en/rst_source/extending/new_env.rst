Add an Env
==========

Add a custom Python task, a multi-process CPU simulator, a native batched GPU simulator, or an external OpenEnv service to RLinf so training scripts and Hydra configs can drive it through ``EnvServer`` and ``EnvClient``. Every environment in RLinf implements one of two core base classes—``Env`` for single-instance episodes or ``VectorEnv`` for batched scenes—and you can register and serve out-of-tree environments from your own repository without forking RLinf.

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - Environment Type
     - Interface or Utility
     - When to Use
   * - Single-instance task
     - ``Env``
     - Shell/coding tasks or games where one object runs one episode
   * - Agent task (single or multi-sandbox)
     - ``AgentEnv`` + ``@tool``
     - Async agent tasks with one or more named sandboxes, published ports, and automatic MCP serving
   * - Multi-process CPU simulator
     - ``VectorEnv`` + ``BatchVectorEnv``
     - Single-scene CPU simulators (such as MuJoCo, LIBERO, or CALVIN) parallelized across ``N`` worker processes
   * - Native batched simulator
     - ``VectorEnv`` (or ``gym.Env``)
     - GPU physics engines or simulators that step ``num_envs`` scenes in one batch
   * - External OpenEnv server
     - ``OpenEnvAdapter`` + ``openenv.yaml``
     - Existing HTTP or MCP services speaking the OpenEnv protocol
   * - Physical robot or task
     - See :doc:`new_robot` and :doc:`new_task`
     - Real-world hardware bring-up or tasks on a supported robot

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_dev_paths.svg
   :align: center
   :width: 100%
   :alt: Four developer paths to add an Env to RLinf converging on EnvRegistry, EnvServer, and EnvClient

   Four ways to build or connect an Env, all converging on one registry and runtime.

Single-Instance Env
-------------------

Start here for Python tasks, coding benchmarks, or lightweight simulators where one object represents one episode.

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Method
     - Required
     - Role
   * - ``reset(*, seed, options)``
     - Yes
     - Reset episode state and return ``(obs, info)``.
   * - ``step(action)``
     - Yes
     - Advance one step and return ``(obs, reward, terminated, truncated, info)``.
   * - ``chunk_step(actions)``
     - Optional
     - Execute a sequence or 1D+ array/tensor of actions in one round-trip, stopping early on termination or truncation (defaults to calling ``step`` in a loop).
   * - ``on_release()``
     - Optional
     - Run lightweight per-episode cleanup when a client releases a warm instance without closing the environment (host-local; never exposed over RPC).
   * - ``SandboxedEnv``
     - Optional
     - Subclass ``SandboxedEnv`` instead of ``Env`` when the environment needs an injected command/file sandbox (``self.sandbox`` is bound automatically before ``__init__``).
   * - ``evaluate(sample)``
     - Optional
     - Grade an episode and return a float or ``EvalResult``.
   * - ``get_state()`` / ``load_state()``
     - Optional
     - Snapshot and restore episode state for branching (``fork``) or child-process respawn offload.
   * - ``static_spec(cfg)``
     - Optional
     - Return static metadata (such as schemas or ``{"group_pinned": True}`` for deterministic ``group_id`` shard routing) that clients read on connect, before the first ``reset``.
   * - Custom public methods
     - Optional
     - Every public ``def`` or ``async def`` method is exposed automatically on ``EnvClient``.

Plain Python Env
~~~~~~~~~~~~~~~~

Subclass ``Env``, implement ``reset`` and ``step``, and add any helper methods (such as ``set_goal``) you want clients to call:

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

Because this environment subclasses ``Env`` directly (hosted mode), ``EnvServer`` runs it in-process by default. To isolate each instance in its own OS child process (for thread-unsafe C++ or OpenGL engines, CPU thread limits, or core pinning) without modifying the environment class, attach ``ProcessSandbox`` at launch time:

.. code-block:: python

   from rlinf.envs import EnvServer, ProcessSandbox

   server = EnvServer(
       GridGoalEnv,
       num_envs=4,
       sandbox=ProcessSandbox(num_threads=2),
   )

Running Inside a Sandbox (Injected Sandbox)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When an agent runs untrusted shell commands or modifies files (for example a coding benchmark or SWE-bench), subclass ``SandboxedEnv``. The server starts an isolated sandbox (such as ``NonoSandbox``, ``BwrapSandbox``, or ``ContainerSandbox``) per active instance and binds ``self.sandbox`` automatically before initialization. Your grading logic and hidden test suites stay outside the sandbox on the trusted server side, so untrusted agent commands cannot tamper with them:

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

Implementing ``get_state`` and ``load_state`` lets clients branch episodes with ``client.fork(n)``, combining copy-on-write workspace cloning with your Python episode state. For a ready-made shell environment following this exact pattern, see the built-in ``ShellEnv`` (registered as ``"shell"``).

Agent Env (Multi-Sandbox and MCP Tools)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For async agent tasks such as Code RLVR, SWE-bench, or multi-service web apps, subclass ``AgentEnv``. Access injected sandboxes by role through ``self.sandboxes`` (whether you attach one or several), set ``required_sandboxes`` to validate role names, and mark agent-callable methods with ``@tool``:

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

``EnvServer`` allocates all configured sandboxes atomically (rolling back if any role fails) and serves ``@tool`` methods over MCP Streamable HTTP on the same server URL. Clients pass ``sandbox="<role>"`` on command and file calls, read published ports via ``env.endpoints``, and connect to tools via ``env.mcp_url``.

``@tool`` also works on any ``Env`` subclass and accepts optional MCP ``annotations`` and ``output_schema`` metadata.

To expose dynamic or externally composed toolkits, override ``list_tools()`` and ``call_tool()``. Tools that produce images or structured JSON can return ``MCPToolResult`` (for example, ``MCPToolResult.image(...)``).

Inside a ``MultiAgentLoopWorker`` subclass, call ``self.open_env()`` to connect directly to the runner's server; discarding a group cancels its sandboxes automatically.

Call Flow
~~~~~~~~~

1. ``EnvServer`` hosts ``num_envs`` single-instance environments and exposes the class's public methods over HTTP.
2. Depending on whether the class subclasses ``SandboxedEnv``, ``AgentEnv``, or plain ``Env``, the server injects a single sandbox, injects named sandboxes, or hosts the entire instance in a hosting sandbox (such as ``ProcessSandbox``).
3. ``EnvClient`` connects, occupies an exclusive instance (or addresses one directly with ``client[i]``), and calls ``reset``, ``step``, ``evaluate``, and custom public methods directly.
4. Closing or releasing the client frees the instance immediately for subsequent episodes, runs ``on_release`` on warm instances (retiring the instance if cleanup fails, without respawning offloaded ``ProcessSandbox`` instances), and returns healthy recyclable sandboxes to the warm pool.

Multi-Process CPU Env (BatchVectorEnv)
--------------------------------------

``BatchVectorEnv`` is a public utility that subclasses ``VectorEnv`` to run ``N`` copies of a single-scene CPU simulator across parallel worker processes over local shared-memory IPC. Each worker gets its own OS main thread for OpenGL/EGL rendering, avoids the Python GIL, and applies ``ProcessConfig`` settings directly.

Key Interfaces
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Interface
     - Role
   * - ``BatchVectorEnv(env_fns, ...)``
     - Accepts one factory with ``num_envs=N`` or a list of ``N`` factories, optional ``process=ProcessConfig(...)``, and optional ``worker_offset``, ``total_local_workers``, and ``render_api`` (``"opengl"`` or ``"vulkan"``) for host-aware thread caps, NUMA-local core affinity, and software rendering setup (pass ``in_process=True`` for single-process debugging).
   * - ``reset`` / ``step`` / ``chunk_step``
     - Run all workers (or ``env_ids``) in parallel and stack homogeneous NumPy arrays, PyTorch tensors, or nested dicts.
   * - ``vec[i].method(...)``
     - Invoke any method on worker ``i`` and return its raw result.
   * - ``vec.on(ids).method(...)``
     - Run a method only on the selected worker indices ``ids`` in order.
   * - ``per_env(values)``
     - Scatter per-worker arguments one-to-one in ``call(...)``, ``on(ids)``, or custom broadcast calls.
   * - ``offload()`` / ``onload()``
     - Snapshot worker state via ``get_state() -> bytes``, stop workers to free memory, and respawn with ``load_state(...)`` when configured with ``offload="process_respawn"``.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

For direct local parallelization, pass a single-instance ``Env`` class (or per-worker factories) to ``BatchVectorEnv``:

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

When wrapping a single-scene CPU simulator for Hydra training configs, compose ``BatchVectorEnv`` inside a standard ``VectorEnv`` subclass and forward ``ProcessConfig.from_cfg(cfg)`` so YAML ``process`` settings apply straight to the worker pool:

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

Call Flow
~~~~~~~~~

1. ``EnvServer`` treats your wrapper class like any regular ``VectorEnv`` and runs it in-process unless you attach a sandbox.
2. Inside the wrapper, ``BatchVectorEnv`` resolves per-worker ``ProcessConfig`` values from ``HostCapabilities`` (capping multi-worker numeric threads to ``1``, partitioning NUMA-local CPU spans on multi-NUMA hosts, and configuring software rendering when hardware graphics are absent), spawns ``N`` persistent worker processes, and connects over local shared-memory IPC.
3. Vectorized calls scatter inputs across workers in parallel and stack homogeneous observations before returning; subset calls (``vec[i]`` and ``vec.on(ids)``) touch only the addressed workers.

Native Batched Simulator Env
----------------------------

Use this path when a simulator already steps a batch of ``num_envs`` scenes at once, such as a GPU physics engine (ManiSkill or IsaacLab), or manages its own worker pool or simulator subprocesses (such as RoboTwin or RMBench).

Before initializing OpenGL or Vulkan rendering on hosts that may lack hardware graphics, call ``ProcessConfig.apply_software_render_env("opengl" | "vulkan", ...)`` to configure OSMesa or Mesa lavapipe, shader caching, and ``LP_NUM_THREADS`` automatically. On compute-only hosts it replaces stale parent EGL or hardware Vulkan ICD defaults unless pinned via ``process.env_vars``, while preserving user-set thread limits.

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Method or Attribute
     - Required
     - Role
   * - ``__init__(cfg, num_envs, ...)``
     - Yes
     - Accept Hydra config, ``num_envs``, ``seed_offset``, ``total_num_processes``, and ``worker_info``; seed with ``cfg.seed + seed_offset``.
   * - ``reset(*, seed, options, env_ids)``
     - Yes
     - Reset all scenes (or ``env_ids``) and return ``(obs, info)`` with leading dimension ``num_envs``.
   * - ``step(actions)``
     - Yes
     - Step ``[num_envs, action_dim]`` actions and return ``(obs, reward, terminated, truncated, info)``.
   * - ``num_envs`` and ``device``
     - Yes
     - Report batch size and tensor device for worker batching and placement.
   * - ``chunk_step(chunk_actions)``
     - Optional
     - Execute multi-step action chunks from embodied policies.
   * - ``prepare_actions(raw_chunk_actions, context)``
     - Optional
     - Adapt policy action chunks (rescaling, gripper binarization, coordinate remapping) before ``chunk_step``.
   * - ``get_state()`` / ``load_state()``
     - Optional
     - Serialize and restore simulator state when sharing GPUs with training workers.
   * - ``update_reset_state_ids()``
     - Optional
     - Advance reset state schedules between rollouts (defaults to a no-op on ``VectorEnv``).

Existing ``gym.Env`` simulator wrappers also work as long as they follow this contract and register with ``batched=True``. If a batched simulator needs an isolated OS process (for example IsaacLab's ``AppLauncher`` or main-thread rendering), keep the class itself a plain ``VectorEnv`` and select ``sandbox="process"`` in registration or config—you do not need subprocess boilerplate inside your simulator class.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

The example below implements a complete 2D point-reaching simulator on CPU using ``VectorEnv`` and PyTorch:

.. code-block:: python

   import numpy as np
   import torch

   from rlinf.envs import VectorEnv


   class PointReachEnv(VectorEnv):
       """Vectorized 2D point-reaching environment running on CPU."""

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

.. dropdown:: Optional GPU state offload (``get_state`` and ``load_state``)

   When a GPU simulator shares GPUs with training workers and ``enable_offload: true`` is set, ``EnvServer`` automatically hosts the environment inside a ``ProcessSandbox`` configured with ``offload="process_respawn"``. Offload exits the child process to free GPU memory while the server process stays up across respawns.

   Implement ``get_state`` and ``load_state`` directly on your environment class (returning ``None`` if offload runs before the first ``reset``):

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

Override ``prepare_actions(raw_chunk_actions, context)`` if your simulator must adapt policy action chunks before stepping; omit it to receive raw NumPy arrays:

.. code-block:: python

   import numpy as np

   from rlinf.envs import ActionContext


   class PointReachEnv(VectorEnv):
       ...

       @staticmethod
       def prepare_actions(raw_chunk_actions, context: ActionContext):
           actions = ActionContext.to_numpy(raw_chunk_actions)
           return np.clip(actions * context.action_scale, -1.0, 1.0)

Call Flow
~~~~~~~~~

1. RLinf resolves the registered environment class from ``env_type`` and instantiates one batched environment per pipeline stage (for example ``num_envs=[32, 32]`` for two 32-env stages sharing one GPU server process) with a distinct ``seed_offset``.
2. If a hosting sandbox (such as ``ProcessSandbox``) is configured or ``enable_offload: true`` is set, ``EnvServer`` runs each batched instance inside its own child process transparently.
3. During rollout, ``EnvWorker`` resets and steps each environment (or calls ``chunk_step`` for action-chunk policies), running ``prepare_actions`` on the server right before stepping.
4. Between rollout and actor updates, RLinf calls ``get_state`` and ``load_state`` when simulator offload is enabled.

Register and Run Your Env
-------------------------

Choose the registration level that matches how you use RLinf:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Workflow
     - How to Wire It
     - Best For
   * - Standalone Python library
     - Pass the class directly to ``EnvServer(MyEnv)``
     - Prototyping or custom evaluation loops
   * - Out-of-tree plugin (no fork)
     - ``@register_env`` + ``RLINF_EXT_MODULE`` or ``rlinf.envs`` entry point
     - Keeping your env in a separate repository
   * - Isolated directory install
     - Ship ``manifest.yaml`` and run ``rlinf env install``
     - Conflicting Python dependencies under ``--dir``
   * - Built-in RLinf simulator
     - ``@register_env(..., lazy=True)`` in ``rlinf/envs/sim/<name>/__init__.py``
     - Contributing a new simulator to RLinf

Out-of-Tree Registration
~~~~~~~~~~~~~~~~~~~~~~~~

Decorate your class with ``@register_env``. RLinf infers ``batched=True`` automatically for ``VectorEnv`` subclasses and ``batched=False`` for ``Env`` subclasses.

To set a default sandbox (hosting or injected), pass ``sandbox="process"`` or an injected sandbox name such as ``"nono"`` (see :doc:`../guides/env_server`):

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

Because Ray workers run in separate processes, make your environment discoverable to workers in one of three ways:

- Export ``RLINF_EXT_MODULE=my_pkg.rlinf_ext`` pointing to a module with a ``register()`` function.
- Declare ``[project.entry-points."rlinf.envs"]`` in your package's ``pyproject.toml``.
- Add a ``manifest.yaml`` in your project directory (include your env package in ``deps`` so the isolated venv can import it) and install it with ``rlinf env install ./my_env --dir ./.rlinf``:

  .. code-block:: yaml

     name: grid_goal
     loader: "my_pkg.grid_env:GridGoalEnv"
     deps:
       - "./my_env"
       - "numpy>=1.26"
     verify_import: "my_pkg.grid_env"

Built-In Simulator Registration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In-tree simulators use the same ``@register_env`` decorator inside their own ``rlinf/envs/sim/<name>/__init__.py``—no central registry file needs editing. Pass ``batched=True, lazy=True`` on a deferred loader function so optional simulator dependencies load only when selected, and pass ``sandbox="process"`` only if the simulator requires a dedicated child process by default (such as IsaacLab):

.. code-block:: python

   # rlinf/envs/sim/point_reach/__init__.py
   from rlinf.envs import register_env


   @register_env("point_reach", batched=True, lazy=True)
   def load_point_reach(_env_cfg=None):
       from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

       return PointReachEnv

``EnvRegistry`` discovers every package under ``rlinf/envs/sim/`` automatically. Keep ``__init__.py`` free of simulator or ``torch`` top-level imports so discovery works in lightweight environments.

Config and Launch
~~~~~~~~~~~~~~~~~

Create a static Hydra env config file (for example ``examples/embodiment/config/env/point_reach.yaml``) and select it in a training config or launch command:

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

Then launch training with ``rlinf train <your_config.yaml>``, or start a resident server with ``rlinf env serve`` (see :doc:`../guides/env_server` for isolated ``--dir`` installs, sandbox config, and cluster serving).

Connect an OpenEnv Server
-------------------------

To connect an external service that implements the OpenEnv HTTP protocol (or MCP tools), use ``OpenEnvAdapter`` directly in Python, or install a directory containing ``openenv.yaml`` with ``rlinf env install`` (see :doc:`../guides/env_server`):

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

Local CPU Verification
----------------------

Verify your environment locally on CPU before launching a Ray job:

.. tab-set::

   .. tab-item:: Single-Instance Env

      Run this command without GPU, PyTorch, or Ray to check serving, custom method forwarding, and branching:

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

   .. tab-item:: Injected Sandbox Env

      Verify a ``SandboxedEnv`` coding task with workspace file writes, command execution, grading, and branching without GPU, PyTorch, or Ray. This quick local check uses ``LocalSandbox`` for trusted commands only; use ``NonoSandbox``, ``BwrapSandbox``, or ``ContainerSandbox`` for untrusted code:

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

   .. tab-item:: Multi-Process BatchVectorEnv

      Verify parallel worker stepping, per-worker indexing, subset calls, and ``per_env`` argument scattering on CPU:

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

   .. tab-item:: Batched Simulator Env

      Verify ``reset``, ``step``, tensor shapes, and dtypes directly on CPU:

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

Add an Env
==========

Add an async agent environment or a batched simulator to RLinf so training scripts, rollout loops, and Hydra configs drive it through ``EnvServer`` and ``EnvClient``. Most integrations start from ``AgentEnv`` (agent and tool-use tasks) or ``VectorEnv`` (batched embodied and RL simulators), and you can register out-of-tree environments without forking RLinf.

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - Environment Type
     - Primary Base Class
     - When to Use
   * - Agent & tool-use task
     - ``AgentEnv`` + ``@tool``
     - Coding, SWE-bench, desktop/VM, simulator-tool, or search agents with OpenAI-ready tool schemas, direct ``call_tool()``, optional sandboxes, and built-in MCP serving
   * - Batched simulator
     - ``VectorEnv`` (with ``BatchVectorEnv`` for single-scene CPU sims)
     - GPU physics engines stepping ``num_envs`` scenes per call, or CPU simulators parallelized across worker processes
   * - Physical robot or task
     - See :doc:`new_robot` and :doc:`new_task`
     - Real-world hardware bring-up or tasks on a supported robot

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_dev_paths.svg
   :align: center
   :width: 100%
   :alt: Developer paths to add an Env to RLinf converging on EnvRegistry, EnvServer, and EnvClient

   Primary paths to build and register an Env, converging on one registry and serving runtime.

Agent Env
---------

Start with ``AgentEnv`` for agent and tool-use tasks—both sandboxed tasks (Code RLVR, SWE-bench, desktop/VM, multi-service web apps) and host or subprocess-hosted tasks (search APIs, Python simulator toolkits). By default it runs in-process or inside ``ProcessSandbox``; declare ``required_sandboxes`` to inject one or more named container or exec sandboxes per episode.

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Method or Attribute
     - Required
     - Role
   * - ``setup(sample)``
     - Yes
     - Prepare episode state (or files/services inside ``self.sandboxes``) and return the initial prompt or observation. Can be sync or async.
   * - ``evaluate(sample)``
     - Yes
     - Grade the finished episode on the trusted server side and return a float or ``EvalResult``. Can be sync or async.
   * - ``@tool`` methods
     - Optional
     - Expose async or sync Python methods as tools with auto-generated JSON Schema (from type hints, ``Annotated[T, "desc"]``, and docstring ``Args:``), ready for both white-box ``env.openai_tools`` / ``env.call_tool()`` and MCP Streamable HTTP.
   * - ``required_sandboxes`` / ``sandbox_mode``
     - Optional
     - Declare injected sandbox role names (for example ``("app", "db")``, which sets ``SandboxMode.INJECT``) or override ``sandbox_mode`` explicitly (``HOST``, ``INJECT``, or ``NONE``).
   * - ``max_clients``
     - Optional
     - Defaults to ``None`` on ``AgentEnv`` so concurrent rollouts share each hosted instance (for example retrieval or stateless code tools). Set ``max_clients = 1`` for stateful per-episode environments or per-episode sandboxes to enable exclusive ownership, warm pools, and ``fork(n)``.
   * - ``list_tools()`` / ``call_tool()``
     - Optional
     - Override to expose dynamic or externally composed toolkits and return multimodal ``ToolResult`` values.
   * - ``get_state()`` / ``load_state()``
     - Optional
     - Snapshot and restore Python episode state so clients can branch with ``fork(n)``.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Subclass ``AgentEnv``, declare ``required_sandboxes`` when the task needs injected sandboxes (omit it for search APIs or ``ProcessSandbox``-hosted simulators), and mark callable methods with ``@tool``:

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

``EnvServer`` allocates all configured sandbox roles atomically (rolling back if any role fails), returns OpenAI-ready schemas in ``env.openai_tools``, and mounts MCP tools at ``env.mcp_url`` on the same server URL.

Connect From AgentLoopWorker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Agent runners start and stop the environment server automatically from your YAML config. Inside an ``AgentLoopWorker`` subclass, open a per-episode handle with ``self.open_env()`` (pass ``env_name=...`` when using heterogeneous ``env.train.envs.<name>`` configs); discarding a rollout group cancels its in-flight instances automatically:

.. code-block:: python

   async with self.open_env() as env:
       obs, _ = await env.reset(options=sample, timeout_s=300.0)
       # White-box agent: feed env.openai_tools to apply_chat_template(tools=...),
       # then invoke parsed tool calls via call_env_tools() or env.call_tool():
       prompt_ids = self.tokenizer.apply_chat_template(
           [{"role": "user", "content": str(obs)}],
           tools=env.openai_tools,
           add_generation_prompt=True,
           tokenize=True,
           return_dict=False,
       )
       tool_msgs = await self.call_env_tools(env, tool_requests)
       # Black-box MCP agent: pass env.mcp_url directly to your external MCP client.
       result = await env.evaluate(sample=sample, timeout_s=120.0)

Call Flow
~~~~~~~~~

1. ``EnvServer`` allocates the environment (and any configured sandboxes, waiting for readiness probes) and exposes published ports in ``env.endpoints``.
2. ``reset(options=sample)`` runs ``setup(sample)`` and refreshes ``env.openai_tools``, ``env.tools``, and ``env.mcp_url``.
3. During the episode, white-box agents call ``env.call_tool()`` (or ``self.call_env_tools()``) over binary RPC and black-box MCP clients call ``POST /mcp/{client_id}``; grading stays on the trusted server side.
4. Exiting the client context (or discarding a rollout group) cancels active calls; for exclusive environments (``max_clients = 1``), it also closes dirty service containers and recycles clean instances into the warm pool, while shared environments (``max_clients = None``) keep the hosted instance warm for other clients.

.. dropdown:: Dynamic and multimodal tools (``list_tools``, ``call_tool``, and ``ToolResult``)

   Override ``list_tools()`` and ``call_tool()`` on any ``AgentEnv`` or ``Env`` when the toolset changes at runtime or wraps an external toolkit.

   Use ``ToolSpec.from_openai_dict`` to convert existing OpenAI tool dicts, and return ``ToolResult`` for image or structured JSON outputs:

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
              png_bytes = b""  # PNG bytes from your camera
              return ToolResult.image(
                  png_bytes,
                  mime_type="image/png",
                  text="Wrist frame captured.",
                  structured_content={"camera": "wrist"},
              )

          def evaluate(self, sample: dict | None = None) -> float:
              return 1.0

.. dropdown:: Plain single-instance ``Env`` (no sandbox or ``ProcessSandbox``)

   For lightweight Python games, custom evaluation tasks, or single-scene simulators without an injected command sandbox, subclass ``Env`` and implement ``reset`` and ``step``.

   Optional hooks include action-chunk stepping (``chunk_step``), episode grading (``evaluate``), state snapshots (``get_state`` / ``load_state``), and warm-instance cleanup (``on_release``).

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

   Plain ``Env`` subclasses run in-process by default; attach ``ProcessSandbox`` at launch time to isolate each instance in its own OS child process without changing environment code:

   .. code-block:: python

      from rlinf.envs import EnvServer, ProcessSandbox

      server = EnvServer(
          GridGoalEnv,
          num_envs=4,
          sandbox=ProcessSandbox(num_threads=2),
      )

.. dropdown:: Single-sandbox ``SandboxedEnv`` (custom ``reset`` / ``step`` loop)

   When you want a single injected ``self.sandbox`` with a custom reset/step loop (as in the built-in ``ShellEnv``), subclass ``SandboxedEnv``:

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

   Implementing ``get_state`` and ``load_state`` lets clients branch episodes with ``client.fork(n)``, combining copy-on-write workspace cloning with Python episode state.

.. dropdown:: External OpenEnv server (``OpenEnvAdapter``)

   To connect an existing HTTP or MCP service that implements the OpenEnv protocol, use ``OpenEnvAdapter`` directly in Python or install a directory containing ``openenv.yaml`` with ``rlinf env install`` (see :doc:`../guides/env_server`):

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

Start with ``VectorEnv`` for embodied and RL simulators that step ``num_envs`` scenes per call—either natively on GPU (such as ManiSkill or IsaacLab) or by parallelizing a single-scene CPU simulator across worker processes with ``BatchVectorEnv``.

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

Existing ``gym.Env`` simulator wrappers also work when registered with ``batched=True``. If a batched simulator needs an isolated OS process (for example IsaacLab's ``AppLauncher`` or main-thread rendering), keep the class a plain ``VectorEnv`` and select ``sandbox="process"`` in registration or YAML.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

The example below implements a complete 2D point-reaching simulator using ``VectorEnv`` and PyTorch:

.. code-block:: python

   import numpy as np
   import torch

   from rlinf.envs import ActionContext, VectorEnv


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

       @staticmethod
       def prepare_actions(raw_chunk_actions, context: ActionContext):
           actions = ActionContext.to_numpy(raw_chunk_actions)
           return np.clip(actions * context.action_scale, -1.0, 1.0)

Parallelize CPU Simulators
~~~~~~~~~~~~~~~~~~~~~~~~~~

To wrap a single-scene CPU simulator (such as MuJoCo, LIBERO, or CALVIN) into a ``VectorEnv`` without writing multiprocessing code, compose ``BatchVectorEnv`` inside your subclass.

It spawns ``N`` worker processes over local shared-memory IPC, gives each worker an OS main thread for OpenGL/EGL rendering, and forwards Hydra process settings via ``ProcessConfig.from_cfg(cfg)``:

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

1. RLinf resolves the registered class from ``env_type`` and instantiates one batched environment per pipeline stage with a distinct ``seed_offset``.
2. When ``enable_offload: true`` or ``sandbox="process"`` is configured, ``EnvServer`` hosts each batched instance inside its own child process; CPU wrappers built with ``BatchVectorEnv`` manage their own worker pool in-process.
3. During rollout, ``EnvWorker`` calls ``reset``, ``step``, or ``chunk_step``, running ``prepare_actions`` on the server right before stepping.
4. Between rollout and actor updates, RLinf calls ``get_state`` and ``load_state`` when simulator offload is enabled.

.. dropdown:: Optional GPU state offload (``get_state`` and ``load_state``)

   When a GPU simulator shares GPUs with training workers and ``enable_offload: true`` is set, ``EnvServer`` hosts the environment inside a ``ProcessSandbox`` with ``offload="process_respawn"``. Offload exits the child process to free GPU memory while the server stays up across respawns:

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

.. dropdown:: Direct ``BatchVectorEnv`` API (per-worker indexing, subsets, and ``per_env``)

   You can also drive ``BatchVectorEnv`` directly in local scripts for per-worker indexing (``vec[i]``), subset calls (``vec.on(ids)``), and one-to-one argument scattering (``per_env``):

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

   Pass ``in_process=True`` for single-process debugging, or set ``render_api`` (OpenGL or Vulkan) and ``worker_offset`` for host-aware thread caps, NUMA-local core affinity, and software rendering. For standalone simulators on compute-only hosts, call ``ProcessConfig.apply_software_render_env("opengl")`` (or ``"vulkan"``) before initializing graphics.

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
     - Isolating conflicting Python dependencies under ``--dir``
   * - Built-in RLinf simulator
     - ``@register_env(..., lazy=True)`` in ``rlinf/envs/sim/<name>/__init__.py``
     - Contributing a new simulator to RLinf

Out-of-Tree Registration
~~~~~~~~~~~~~~~~~~~~~~~~

Decorate your class with ``@register_env``; RLinf infers batched mode automatically from the base class (``VectorEnv`` vs. ``AgentEnv``):

.. code-block:: python

   from rlinf.envs import AgentEnv, VectorEnv, register_env


   @register_env("app_db_agent", sandbox={"app": "container", "db": "container"})
   class AppDbAgentEnv(AgentEnv):
       ...

   @register_env("point_reach")
   class PointReachEnv(VectorEnv):
       ...

Because Ray workers run in separate processes, make your environment discoverable to workers in one of three ways:

- Export ``RLINF_EXT_MODULE=my_pkg.rlinf_ext`` pointing to a module with a ``register()`` function.
- Declare ``[project.entry-points."rlinf.envs"]`` in your package's ``pyproject.toml``.
- Add a ``manifest.yaml`` in your project directory (include your env package in ``deps`` so the isolated venv can import it) and install it with ``rlinf env install ./my_env --dir ./.rlinf``:

  .. code-block:: yaml

     name: app_db_agent
     loader: "my_pkg.app_db_env:AppDbAgentEnv"
     sandbox: {app: container, db: container}
     deps:
       - "./my_env"
     verify_import: "my_pkg.app_db_env"

Built-In Simulator Registration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In-tree simulators use the same ``@register_env`` decorator inside ``rlinf/envs/sim/<name>/__init__.py``. Pass ``batched=True, lazy=True`` on a loader function so optional simulator dependencies load only when selected:

.. code-block:: python

   # rlinf/envs/sim/point_reach/__init__.py
   from rlinf.envs import register_env


   @register_env("point_reach", batched=True, lazy=True)
   def load_point_reach(_env_cfg=None):
       from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

       return PointReachEnv

``EnvRegistry`` discovers every package under ``rlinf/envs/sim/`` automatically. Keep ``__init__.py`` free of simulator or ``torch`` top-level imports.

For a lazy-registered shared ``AgentEnv``, pass ``max_clients=None`` alongside ``lazy=True`` so the manifest matches the class before loading.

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

Then launch training with ``rlinf train <your_config.yaml>``, or start a resident server with ``rlinf env serve`` (see :doc:`../guides/env_server` for sandbox configuration, readiness probes, and cluster serving).

Local CPU Verification
----------------------

Verify your environment locally on CPU before launching a Ray job:

.. tab-set::

   .. tab-item:: Agent Env

      Verify ``AgentEnv`` sandbox injection, ``@tool`` discovery, MCP URL exposure, and grading without GPU, PyTorch, or Ray (this local check uses ``LocalSandbox`` for trusted commands; use a restricted sandbox for untrusted code):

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

      Verify ``VectorEnv`` tensor shapes and dtypes directly on CPU (or replace ``PointReachEnv`` with your ``BatchVectorEnv`` wrapper):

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

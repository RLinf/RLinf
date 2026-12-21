Add an Env
==========

Add a custom Python task, a batched simulator, or an external OpenEnv service to RLinf so training scripts and Hydra configs can drive it through ``EnvServer`` and ``EnvClient``. Out-of-tree environments can be served or registered from your own repository without forking RLinf.

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Environment Type
     - Base Class or Adapter
     - When to Use
   * - Single-instance task
     - ``Env`` (with optional ``BatchVectorEnv``)
     - Agent tasks, games, or CPU simulators where each instance runs one episode
   * - Batched simulator
     - ``VectorEnv`` (or ``gym.Env``)
     - GPU-parallel or native multi-instance simulators stepping ``num_envs`` at once
   * - External OpenEnv server
     - ``OpenEnvAdapter`` + ``openenv.yaml``
     - Existing HTTP services speaking the OpenEnv protocol
   * - Physical robot or task
     - See :doc:`new_robot` and :doc:`new_task`
     - Real-world hardware bring-up or tasks on a supported robot

Single-Instance Env
-------------------

Start here for Python tasks, coding benchmarks, or simulators where one object represents one episode.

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
   * - ``evaluate(sample)``
     - Optional
     - Grade an episode and return a float or ``EvalResult``.
   * - ``on_release()``
     - Optional
     - Clean up per-episode state when a client releases a reused instance.
   * - ``static_spec(cfg)``
     - Optional
     - Return static metadata (such as schemas) that clients can read on connect, before the first ``reset``.
   * - Custom public methods
     - Optional
     - Any public ``def`` or ``async def`` method is exposed automatically on ``EnvClient``.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Subclass ``Env`` and implement ``reset`` and ``step``. Public helper methods such as ``set_goal`` are forwarded to remote clients automatically:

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

To run each hosted instance in its own child process (for thread-unsafe C++ or OpenGL simulators, CPU thread limits, or core pinning), pass ``process=True`` or a ``ProcessConfig`` to ``EnvServer`` or ``EnvClient.launch``.

To run multiple copies of a single-instance ``Env`` as one vectorized handle across worker processes, wrap it with ``BatchVectorEnv``. It supports per-worker indexing, subset targeting via ``on(ids)``, and per-worker arguments via ``per_env(...)``:

.. code-block:: python

   from rlinf.envs import BatchVectorEnv, ProcessConfig

   with BatchVectorEnv(
       GridGoalEnv,
       num_envs=4,
       process=ProcessConfig(num_threads=2),
   ) as vec_env:
       obs, info = vec_env.reset(seed=0)
       obs, rewards, terminated, truncated, info = vec_env.step([1, 2, 1, 3])
       vec_env[0].set_goal(8)

Call Flow
~~~~~~~~~

1. ``EnvServer`` hosts ``num_envs`` single-instance environments and exposes the class's public methods over HTTP.
2. ``EnvClient`` connects and claims an exclusive instance (or indexes one directly with ``client[i]``).
3. Calls to ``reset``, ``step``, ``evaluate``, or custom public methods run on that bound instance and return directly.
4. Closing the client releases its instance immediately so subsequent episodes can reuse it.

Batched Simulator Env
---------------------

Use this path when a simulator already steps a batch of ``num_envs`` instances at once, such as a GPU physics engine.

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
     - Reset all environments (or ``env_ids``) and return ``(obs, info)`` with leading dimension ``num_envs``.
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

Existing ``gym.Env`` simulator wrappers also work as long as they follow this contract and register with ``mode=EnvMode.VECTOR``.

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

.. dropdown:: Optional GPU state offload (``get_state`` and ``load_state``)

   When a GPU simulator shares GPUs with training workers and ``enable_offload: true`` is set, ``EnvServer`` hosts the environment in a respawnable child process. Offload frees all GPU memory while video recording and delay wrappers stay in the server process and keep their state across respawns.

   Implement ``get_state`` and ``load_state`` on your environment class (returning ``None`` if offload runs before the first ``reset``):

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

If a simulator needs action rescaling, gripper binarization, or coordinate remapping, override ``prepare_actions(raw_chunk_actions, context)`` directly on the environment class. Omit it to pass policy actions through as NumPy arrays unchanged:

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

1. RLinf resolves the registered environment class from ``env_type`` and instantiates one batched environment per pipeline stage (for example ``num_envs=[32, 32]`` for two 32-env stages in one server) with a distinct ``seed_offset``.
2. During rollout, ``EnvWorker`` resets and steps each environment (or calls ``chunk_step`` for action-chunk policies), running the environment's ``prepare_actions`` on the server right before stepping.
3. Between rollout and actor updates, RLinf calls ``get_state`` and ``load_state`` when simulator offload is enabled.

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
     - Add ``EnvManifest`` to ``BUILTIN_ENV_MANIFESTS``
     - Contributing a new simulator to RLinf

Out-of-Tree Registration
~~~~~~~~~~~~~~~~~~~~~~~~

Decorate your class with ``@register_env``, using ``EnvMode.SESSION`` for single-instance tasks or ``EnvMode.VECTOR`` for batched simulators. Add ``sandbox=...`` only when each lease needs an isolated workspace (see :doc:`../guides/env_server`):

.. code-block:: python

   from rlinf.envs import EnvMode, register_env


   @register_env("grid_goal", mode=EnvMode.SESSION)
   class GridGoalEnv(Env):
       ...

   @register_env("point_reach", mode=EnvMode.VECTOR)
   class PointReachEnv(VectorEnv):
       ...

Because Ray workers run in separate processes, make your environment discoverable to workers in one of three ways:

- Export ``RLINF_EXT_MODULE=my_pkg.rlinf_ext`` pointing to a module with a ``register()`` function.
- Declare ``[project.entry-points."rlinf.envs"]`` in your package's ``pyproject.toml``.
- Add a ``manifest.yaml`` in your project directory and install it into an isolated environment with ``rlinf env install ./my_env --dir ./.rlinf``:

  .. code-block:: yaml

     name: grid_goal
     mode: session
     loader: "my_pkg.grid_env:GridGoalEnv"
     deps:
       - "numpy>=1.26"
     verify_import: "my_pkg.grid_env"

Built-In Simulator Registration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For an in-tree simulator under ``rlinf/envs/sim/<name>/``, add a lazy loader method and ``EnvManifest`` entry to ``BuiltinEnvCatalog`` in ``rlinf/envs/builtins.py``. Wrap the deferred import with ``LazyEnvLoader`` so optional simulator packages are imported only when selected, while keeping full IDE navigation and static type checking:

.. code-block:: python

   # rlinf/envs/builtins.py
   class BuiltinEnvCatalog:
       @staticmethod
       def load_point_reach(_env_cfg=None):
           from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

           return PointReachEnv

   # inside BuiltinEnvCatalog.build_manifests()
   "point_reach": EnvManifest.embodied(
       "point_reach",
       loader=LazyEnvLoader(cls.load_point_reach),
   ),

If the simulator already manages its own worker processes, pass ``manages_subprocesses=True`` to ``EnvManifest.embodied(...)`` so ``EnvServer`` forwards ``process`` settings directly instead of nesting another subprocess.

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

Then launch training with ``rlinf train <your_config.yaml>``, or start a resident server with ``rlinf env serve`` (see :doc:`../guides/env_server` for isolated ``--dir`` installs and cluster serving).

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

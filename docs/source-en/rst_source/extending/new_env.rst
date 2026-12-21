Add an Env
==========

Add a custom Python task, a multi-process CPU simulator, a native batched GPU simulator, or an external OpenEnv service to RLinf so training scripts and Hydra configs can drive it through ``EnvServer`` and ``EnvClient``. You can serve or register out-of-tree environments from your own repository without forking RLinf.

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - Environment Type
     - Base Class or Adapter
     - When to Use
   * - Single-instance task
     - ``Env``
     - Agent tasks, games, or benchmarks where one object runs one episode
   * - Multi-process CPU simulator
     - ``BatchVectorEnv``
     - Single-scene CPU simulators (such as MuJoCo, LIBERO, or CALVIN) scaled to ``N`` worker processes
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
   * - ``evaluate(sample)``
     - Optional
     - Grade an episode and return a float or ``EvalResult``.
   * - ``on_release()``
     - Optional
     - Clean up per-episode state when a client releases a reused instance.
   * - ``static_spec(cfg)``
     - Optional
     - Return static metadata (such as schemas) that clients read on connect, before the first ``reset``.
   * - Custom public methods
     - Optional
     - Every public ``def`` or ``async def`` method is exposed automatically on ``EnvClient``.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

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

To run each hosted instance in its own child process (for thread-unsafe C++ or OpenGL engines, CPU thread limits, or core pinning), pass ``process=True`` or a ``ProcessConfig`` to ``EnvServer`` or ``EnvClient.launch``.

Call Flow
~~~~~~~~~

1. ``EnvServer`` hosts ``num_envs`` single-instance environments and exposes the class's public methods over HTTP.
2. ``EnvClient`` connects and occupies an exclusive instance (or addresses one directly with ``client[i]``).
3. Calls to ``reset``, ``step``, ``evaluate``, and custom public methods run on that bound instance and return directly.
4. Closing the client releases the instance immediately so subsequent episodes can reuse it.

Multi-Process CPU Env (BatchVectorEnv)
--------------------------------------

Use ``BatchVectorEnv`` to run ``N`` copies of a single-scene CPU simulator across parallel worker processes behind one ``VectorEnv`` handle over local shared-memory IPC. Each worker gets its own OS main thread for OpenGL/EGL rendering, avoids the Python GIL, and receives ``ProcessConfig`` settings directly.

Key Interfaces
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Interface
     - Role
   * - ``BatchVectorEnv(env_fns, ...)``
     - Accepts either one factory with ``num_envs=N`` or a list of ``N`` factories, plus optional ``process=ProcessConfig(...)`` (pass ``in_process=True`` for single-process debugging).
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

When wrapping a single-scene CPU simulator for Hydra training configs, compose ``BatchVectorEnv`` inside a ``VectorEnv`` subclass and forward ``ProcessConfig.from_cfg(cfg)`` so YAML ``process:`` settings apply straight to the worker pool:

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

Call Flow
~~~~~~~~~

1. ``BatchVectorEnv`` spawns ``N`` persistent worker processes, applies ``ProcessConfig`` (threads, affinity, env vars) inside each worker, and connects over local shared-memory IPC.
2. Vectorized calls scatter inputs across workers in parallel and stack homogeneous observations before returning.
3. Subset calls (``vec[i]`` and ``vec.on(ids)``) touch only the addressed workers, leaving others idle.
4. When hosted by ``EnvServer`` with ``manages_subprocesses=True`` (see `Built-In Simulator Registration`_), the outer server runs your wrapper class in-process while ``BatchVectorEnv`` owns the single subprocess layer.

Native Batched Simulator Env
----------------------------

Use this path when a simulator already steps a batch of ``num_envs`` scenes at once, such as a GPU physics engine (ManiSkill or IsaacLab).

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

   When a GPU simulator shares GPUs with training workers and ``enable_offload: true`` is set, ``EnvServer`` hosts the environment in a respawnable child process. Offload exits the child process to free GPU memory while the server process stays up across respawns.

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
2. During rollout, ``EnvWorker`` resets and steps each environment (or calls ``chunk_step`` for action-chunk policies), running ``prepare_actions`` on the server right before stepping.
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
     - Add an ``EnvManifest`` to ``BuiltinEnvCatalog`` in ``rlinf/envs/builtins.py``
     - Contributing a new simulator to RLinf

Out-of-Tree Registration
~~~~~~~~~~~~~~~~~~~~~~~~

Decorate your class with ``@register_env``, using ``EnvMode.SESSION`` for single-instance tasks or ``EnvMode.VECTOR`` for batched simulators (including ``BatchVectorEnv`` wrappers). Add ``sandbox=...`` only when each active session needs an isolated workspace (see :doc:`../guides/env_server`):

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

For an in-tree simulator under ``rlinf/envs/sim/<name>/``, add a loader method and an ``EnvManifest`` entry to ``BuiltinEnvCatalog`` in ``rlinf/envs/builtins.py``. Wrap the deferred import in ``LazyEnvLoader`` so optional simulator packages load only when selected:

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

When a built-in simulator wraps ``BatchVectorEnv`` (or otherwise manages its own worker processes), pass ``manages_subprocesses=True`` to ``EnvManifest.embodied(...)`` so ``EnvServer`` forwards ``process`` settings directly without nesting another subprocess.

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

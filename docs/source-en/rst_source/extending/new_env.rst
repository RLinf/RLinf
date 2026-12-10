Simulator Env
=============

Wrap a vectorized simulator as a ``gym.Env`` and register it so any embodied RL config can select it with ``env.train.env_type`` or ``env.eval.env_type``.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Item
     - Details
   * - Files to create/edit
     - ``rlinf/envs/sim/<name>/`` (or an external package) and ``examples/embodiment/config/env/<name>.yaml``
   * - Extension point
     - ``register_env`` + ``RLINF_EXT_MODULE`` (out-of-tree), or ``rlinf/envs/__init__.py`` (in-tree)
   * - Required interface
     - ``gym.Env`` with ``reset``, ``step``, ``num_envs``, ``total_num_group_envs``, and ``device``
   * - Local CPU verification
     - Verify registration, ``reset``, and ``step`` on the example env without launching Ray

1. Implement a Vectorized Environment
-------------------------------------

Place your simulator package under ``rlinf/envs/sim/<name>/`` with an ``__init__.py`` (or in an external package). Every simulator wrapper inherits from ``gym.Env`` and manages ``num_envs`` parallel instances per worker stage.

The example below implements a complete, runnable 2D point-reaching environment (PointReachEnv) using only ``torch`` and ``gymnasium`` so you can inspect the exact tensor shapes and run it on CPU. Save it as ``rlinf/envs/sim/point_reach/point_reach_env.py`` (or in your own package such as ``my_pkg/point_reach_env.py``):

.. code-block:: python

   import gymnasium as gym
   import numpy as np
   import torch


   class PointReachEnv(gym.Env):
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
           self._num_envs = num_envs
           self.seed = cfg.seed + seed_offset
           self.total_num_processes = total_num_processes
           self.worker_info = worker_info
           self.group_size = cfg.group_size
           self.num_group = self._num_envs // self.group_size
           self.max_episode_steps = cfg.max_episode_steps
           self._device = torch.device("cpu")
           self._generator = torch.Generator(device=self._device).manual_seed(self.seed)

           self.action_space = gym.spaces.Box(
               low=-1.0, high=1.0, shape=(2,), dtype=np.float32
           )
           self.observation_space = gym.spaces.Dict(
               {
                   "states": gym.spaces.Box(
                       low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
                   )
               }
           )
           self.pos = torch.zeros(self._num_envs, 2, device=self._device)
           self.target = torch.zeros(self._num_envs, 2, device=self._device)
           self.elapsed_steps = torch.zeros(
               self._num_envs, dtype=torch.long, device=self._device
           )

       @property
       def num_envs(self) -> int:
           return self._num_envs

       @property
       def total_num_group_envs(self) -> int:
           return self.num_group

       @property
       def device(self) -> torch.device:
           return self._device

       def _get_obs(self) -> dict[str, torch.Tensor]:
           return {"states": torch.cat([self.pos, self.target], dim=-1)}

       def reset(self, *, seed: int | None = None, options: dict | None = None):
           if seed is not None:
               self._generator.manual_seed(seed)
           self.pos.zero_()
           self.target = (
               torch.rand(
                   self._num_envs, 2, generator=self._generator, device=self._device
               )
               * 2.0
               - 1.0
           )
           self.elapsed_steps.zero_()
           return self._get_obs(), {}

       def step(self, actions: torch.Tensor | np.ndarray):
           actions = torch.as_tensor(
               actions, dtype=torch.float32, device=self._device
           ).clamp(-1.0, 1.0)
           self.pos = self.pos + 0.1 * actions
           self.elapsed_steps += 1

           dist = torch.linalg.norm(self.pos - self.target, dim=-1)
           reward = -dist
           terminated = dist < 0.05
           truncated = self.elapsed_steps >= self.max_episode_steps
           info = {"distance": dist, "success": terminated}
           return self._get_obs(), reward, terminated, truncated, info

How ``EnvWorker`` interacts with this class, in call order:

- ``__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)``: ``EnvWorker`` passes the Hydra env config, the number of parallel environments for this pipeline stage, a unique ``seed_offset`` per stage, ``total_num_processes``, and ``worker_info``. Use ``cfg.seed + seed_offset`` so ranks do not sample identical rollouts.
- ``reset(seed=None, options=None)``: resets all ``num_envs`` instances and returns ``(obs, info)`` where every tensor in ``obs`` has leading batch dimension ``num_envs`` (here ``states`` has shape ``[num_envs, 4]``).
- ``step(actions)``: accepts actions of shape ``[num_envs, action_dim]`` and returns ``(obs, reward, terminated, truncated, info)`` where ``reward`` is float tensor ``[num_envs]`` and ``terminated`` / ``truncated`` are boolean tensors ``[num_envs]``.
- ``num_envs``, ``total_num_group_envs``, and ``device``: properties read by ``EnvWorker`` and wrappers for batching, GRPO group indexing, and device placement.

.. note::

   Embodied policies that output multi-step action chunks call ``chunk_step(chunk_actions)`` on the environment (see ``rlinf/envs/sim/maniskill/maniskill_env.py`` for a full ``chunk_step`` and ``auto_reset`` implementation).

2. Add Offload Support (Optional)
---------------------------------

If your GPU simulator shares devices with actor or rollout workers, support offloading by serializing simulator and RNG state in ``get_state()`` and restoring it in ``load_state()`` (see ``EnvOffloadMixin`` and ``ManiskillOffloadEnv`` in ``rlinf/envs/sim/maniskill/maniskill_offload_env.py``):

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
           buffer = io.BytesIO()
           torch.save(state, buffer)
           return buffer.getvalue()

       def load_state(self, state_buffer: bytes) -> None:
           state = torch.load(
               io.BytesIO(state_buffer), map_location="cpu", weights_only=True
           )
           self.pos = state["pos"].to(self._device)
           self.target = state["target"].to(self._device)
           self.elapsed_steps = state["elapsed_steps"].to(self._device)
           self._generator.set_state(state["rng_state"])

3. Register the Environment and Format Actions
----------------------------------------------

Register your ``env_type`` so RLinf recognizes it in configs and loads optional simulator dependencies only when selected. ``register_env`` accepts either a ``gym.Env`` subclass directly or a lazy ``loader(env_cfg)`` callable.

If your simulator uses policy actions directly, omit ``prepare_actions`` and RLinf passes actions through unchanged. Choose how to host your code:

.. tab-set::

   .. tab-item:: In-Tree (Inside RLinf)
      :sync: ext-in-tree

      Register the environment in ``_register_builtin_envs`` inside ``rlinf/envs/__init__.py`` with a lazy loader and optional action formatter (add any shared helper to ``rlinf/envs/action_utils.py``):

      .. code-block:: python

         def _load_point_reach(_env_cfg):
             from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

             return PointReachEnv


         def _prepare_point_reach(*, raw_chunk_actions, action_scale=1.0, **_kwargs):
             import numpy as np

             return np.clip(raw_chunk_actions * action_scale, -1.0, 1.0)


         SupportedEnvType.POINT_REACH = register_env(
             "point_reach",
             _load_point_reach,
             prepare_actions=_prepare_point_reach,
             force=True,
         )

   .. tab-item:: Out-of-Tree (External Repo)
      :sync: ext-out-of-tree

      Install your package (``pip install -e .``) or add its parent directory to ``PYTHONPATH``, then define a ``register()`` hook so RLinf registers the env before validating configs or creating env workers (see :ref:`out-of-tree-extensions`):

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         import numpy as np

         from rlinf.envs import register_env


         def load_point_reach(env_cfg):
             from my_pkg.point_reach_env import PointReachEnv

             return PointReachEnv


         def prepare_point_reach_actions(raw_chunk_actions, action_scale=1.0, **_kwargs):
             return np.clip(raw_chunk_actions * action_scale, -1.0, 1.0)


         def register():
             register_env(
                 "point_reach",
                 load_point_reach,
                 prepare_actions=prepare_point_reach_actions,
             )

      Export the module path before launching:

      .. code-block:: bash

         export PYTHONPATH="/path/to/ext_parent:${PYTHONPATH}"
         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

Pass ``supports_offload=False`` if your simulator cannot suspend and resume, ``validate_cfg`` for custom config checks, or ``force=True`` to override a built-in env (see :doc:`../reference/api/env`).

4. Add a Hydra Configuration Preset
-----------------------------------

Create a Hydra preset at ``examples/embodiment/config/env/point_reach.yaml`` with static defaults:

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

Reference the preset in an embodied RL YAML defaults list (``- env/point_reach@env.train``) or override it on the command line (export ``RLINF_EXT_MODULE`` first for out-of-tree envs):

.. code-block:: bash

   RLINF_EXT_MODULE=my_pkg.rlinf_ext bash examples/embodiment/run_embodiment.sh <config_name> env@env.train=point_reach

5. Verify Locally on CPU
------------------------

Run this script before launching Ray to verify registration, ``prepare_actions``, ``reset``, and ``step``. If you already exported ``RLINF_EXT_MODULE``, you can omit the inline ``register_env`` call below:

.. code-block:: python

   import numpy as np
   import torch
   from omegaconf import OmegaConf

   from rlinf.envs import SupportedEnvType, get_env_cls, register_env
   from rlinf.envs.action_utils import prepare_actions
   from rlinf.envs.sim.point_reach.point_reach_env import (  # or from my_pkg.point_reach_env
       PointReachEnv,
   )

   register_env(
       "point_reach",
       PointReachEnv,
       prepare_actions=lambda raw_chunk_actions, action_scale=1.0, **_kwargs: np.clip(
           raw_chunk_actions * action_scale, -1.0, 1.0
       ),
       force=True,
   )
   assert SupportedEnvType("point_reach").value == "point_reach"

   cfg = OmegaConf.create(
       {
           "env_type": "point_reach",
           "total_num_envs": 8,
           "group_size": 4,
           "max_episode_steps": 50,
           "seed": 42,
       }
   )
   env_cls = get_env_cls(cfg.env_type, cfg)
   env = env_cls(cfg, num_envs=cfg.total_num_envs)

   obs, info = env.reset(seed=42)
   assert obs["states"].shape == (8, 4) and info == {}

   raw_chunk = np.full((env.num_envs, 1, 2), 2.0, dtype=np.float32)
   prepared = prepare_actions(
       raw_chunk_actions=raw_chunk,
       env_type=cfg.env_type,
       model_type="mlp_policy",
       num_action_chunks=1,
       action_dim=2,
   )
   assert np.allclose(prepared, 1.0)

   next_obs, reward, terminated, truncated, step_info = env.step(prepared[:, 0])
   assert next_obs["states"].shape == (8, 4)
   assert reward.shape == (8,) and reward.dtype == torch.float32
   assert terminated.shape == (8,) and terminated.dtype == torch.bool
   assert truncated.shape == (8,) and truncated.dtype == torch.bool
   assert "distance" in step_info and "success" in step_info
   assert env.total_num_group_envs == 2 and env.device == torch.device("cpu")
   print("PointReachEnv check passed:", env.num_envs, env.device)

Expected output:

.. code-block:: text

   PointReachEnv check passed: 8 cpu

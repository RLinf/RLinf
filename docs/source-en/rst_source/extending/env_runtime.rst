Custom Env and Runtime
======================

Register an out-of-tree environment or add a custom isolation driver without modifying RLinf's core files. Once registered, ``EnvPool``, ``EnvServer``, ``rlinf env``, and ``EnvWorker`` can run your environment or runtime by name.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - Component
     - Extension Point
     - Role
   * - Custom environment
     - ``@EnvRegistry.register`` or ``rlinf.envs`` entry point
     - Declares mode, runtime, and loader for ``EnvPool`` and ``EnvWorker``
   * - Isolation runtime driver
     - ``@RuntimeRegistry.register`` + ``RuntimeDriver``
     - Probes host support, spawns isolated instances, and cleans them up
   * - Running instance
     - ``RuntimeInstance`` / ``LocalWorkspaceInstance``
     - Executes commands, reads/writes files, checks health, and resets state
   * - Local CPU verification
     - Standalone Python snippet
     - Verifies registration, stepping, and teardown without GPUs or Ray

1. Register a Custom Environment
--------------------------------

You can register environments from your own package through three discovery paths: an in-process decorator (``@EnvRegistry.register``), a Python package entry point under ``[project.entry-points."rlinf.envs"]``, or a local module exported through ``RLINF_EXT_MODULE``.

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Contract
     - Required
     - Role
   * - ``EnvManifest`` / ``@EnvRegistry.register``
     - Yes
     - Declares ``mode`` (``"vector"`` or ``"session"``), ``runtime``, ``loader``, and optional ``action_preparer``
   * - ``reset()`` and ``step(actions)``
     - Yes (vector mode)
     - Batched environment reset and step matching ``num_envs``
   * - ``chunk_step(actions)``
     - Optional
     - Multi-step action-chunk stepping used by embodied training workers (falls back to sequential ``step()`` calls when omitted)

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Save this module as ``my_env_plugin.py`` in your own repository:

.. code-block:: python

   import torch
   from rlinf.envs import EnvRegistry


   @EnvRegistry.register("counter_vec", mode="vector", runtime="venv")
   class CounterVecEnv:
       """Minimal vectorized environment running on CPU."""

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
       """Entry hook imported when RLINF_EXT_MODULE=my_env_plugin is set."""

Ray workers run in separate processes, so export ``RLINF_EXT_MODULE=my_env_plugin`` before launching—or declare the ``rlinf.envs`` entry point in ``pyproject.toml``—so every worker loads the plugin.

Call Flow
~~~~~~~~~

1. ``EnvRegistry.get("counter_vec")`` loads entry points and ``RLINF_EXT_MODULE`` hooks, then returns the registered ``EnvManifest``.
2. ``EnvPool("counter_vec", num_envs=4).sync()`` resolves the loader and constructs CounterVecEnv directly on the calling thread.
3. Training workers or standalone scripts drive ``reset()``, ``step()``, and ``close()`` through the shared pool handle.

2. Add a Custom Runtime Driver
------------------------------

Implement ``RuntimeDriver`` and ``RuntimeInstance`` (or subclass ``LocalWorkspaceInstance`` for host-directory sandboxes) to plug in a new isolation backend such as a custom OS sandbox or VM launcher.

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Method
     - Required
     - Role
   * - ``RuntimeDriver.probe()``
     - Yes
     - Reports ``RuntimeCapabilities`` and host availability
   * - ``RuntimeDriver.spawn(manifest, lease)``
     - Yes
     - Allocates workspace and launches an isolated ``RuntimeInstance``
   * - ``RuntimeDriver.destroy(instance)``
     - Yes
     - Terminates the instance and reclaims workspace idempotently
   * - ``RuntimeInstance.exec(...)``
     - Yes
     - Runs a command inside the isolated instance and returns ``ExecResult``
   * - ``put_file`` / ``get_file`` / ``health`` / ``reset``
     - Yes (inherited in ``LocalWorkspaceInstance``)
     - Transfers workspace files, checks liveness, and clears episode state

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from collections.abc import Sequence
   import shutil

   from rlinf.envs import EnvManifest, RuntimeRegistry
   from rlinf.envs.runtime import (
       CoWWorkspaceMixin,
       ExecResult,
       LeaseSpec,
       LocalWorkspaceInstance,
       RuntimeCapabilities,
       RuntimeDriver,
   )


   class PrefixSandboxInstance(LocalWorkspaceInstance):
       """Runs commands in an isolated scratch workspace."""

       async def exec(
           self,
           command: str | Sequence[str],
           *,
           timeout_s: float = 30.0,
           cwd: str | None = None,
           env: dict[str, str] | None = None,
       ) -> ExecResult:
           self._require_alive()
           run_cwd = (
               CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
               if cwd
               else self.workdir
           )
           argv = ["/bin/sh", "-c", command] if isinstance(command, str) else list(command)
           merged_env = {**self._env_vars, **(env or {})}
           return await self.run_subprocess_exec(
               argv, cwd=run_cwd, env=merged_env, timeout_s=timeout_s
           )


   @RuntimeRegistry.register("prefix_demo", force=True)
   class PrefixSandboxDriver(RuntimeDriver):
       """Example RuntimeDriver backed by CoW host workspaces."""

       @classmethod
       def probe(cls) -> RuntimeCapabilities:
           return RuntimeCapabilities(
               isolation="none", available=True, supports_fork=True
           )

       async def spawn(
           self, manifest: EnvManifest, lease: LeaseSpec
       ) -> PrefixSandboxInstance:
           workdir = CoWWorkspaceMixin.create_workspace(
               lease_id=lease.lease_id,
               base_workdir=lease.base_workdir,
               scratch_root=lease.scratch_root,
           )
           env_vars = self.build_minimal_sandbox_env(
               home_dir=str(workdir),
               manifest_env=manifest.env_vars,
               lease_env=lease.env_vars,
           )
           return PrefixSandboxInstance(
               instance_id=lease.lease_id,
               runtime_name=self.name,
               workdir=workdir,
               env_vars=env_vars,
               owns_workdir=True,
           )

       async def destroy(self, instance: PrefixSandboxInstance) -> None:
           instance._alive = False
           if instance._owns_workdir and instance.workdir.exists():
               shutil.rmtree(instance.workdir, ignore_errors=True)

Call Flow
~~~~~~~~~

1. ``RuntimeRegistry.resolve(manifest, override="prefix_demo")`` calls ``probe()`` and selects PrefixSandboxDriver.
2. When a caller enters ``await pool.acquire()``, ``EnvPool`` calls ``spawn()`` and binds the returned ``RuntimeInstance`` to an ``EnvSession``.
3. Session methods delegate to the instance's ``exec()`` and file methods, and ``session.fork(n)`` calls ``spawn()`` with the parent ``base_workdir``.
4. Leaving the context manager calls ``destroy()`` idempotently.

3. Verify Locally on CPU
------------------------

Run this standalone command to confirm registration, stepping, and teardown on CPU without GPUs or Ray:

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

Where to Go Next
----------------

- Serve and isolate environments from the CLI in :doc:`../guides/env_runtime`.
- Review the unified pool and isolation model in :doc:`../concepts/env_runtime`.
- Wrap a full in-tree physics simulator in :doc:`new_env`.

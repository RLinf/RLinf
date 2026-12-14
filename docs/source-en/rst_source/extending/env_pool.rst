Custom Env and Sandbox
======================

Register an out-of-tree environment or add a custom sandbox without modifying RLinf's core files. Once registered, ``EnvPool``, ``EnvServer``, ``rlinf env``, and ``EnvWorker`` can run your environment or sandbox.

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
     - Declares mode, sandbox, and loader for ``EnvPool`` and ``EnvWorker``
   * - Custom sandbox
     - ``@SandboxRegistry.register`` + ``Sandbox`` / ``LocalWorkspaceSandbox``
     - Probes host support, manages sandbox lifecycle, runs commands, and transfers files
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
     - Declares ``mode`` (``"vector"`` or ``"session"``), ``sandbox``, ``loader``, and optional ``action_preparer``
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


   @EnvRegistry.register("counter_vec", mode="vector", sandbox="venv")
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

2. Add a Custom Sandbox
-----------------------

Subclass ``Sandbox`` (or ``LocalWorkspaceSandbox`` for host-directory sandboxes) to plug in a custom isolation backend such as an OS sandbox or VM launcher. Each subclass holds both its typed configuration blueprint and its live execution methods.

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Method
     - Required
     - Role
   * - ``Sandbox.probe()``
     - Yes
     - Reports ``SandboxCapabilities`` and host availability
   * - ``Sandbox.start(manifest, lease)``
     - Yes
     - Allocates workspace and starts this isolated sandbox instance
   * - ``Sandbox.close()``
     - Yes (inherited in ``LocalWorkspaceSandbox``)
     - Terminates the sandbox and reclaims workspace idempotently
   * - ``Sandbox.exec(...)``
     - Yes
     - Runs a command inside the isolated sandbox and returns ``ExecResult``
   * - ``put_file`` / ``get_file`` / ``health`` / ``reset``
     - Yes (inherited in ``LocalWorkspaceSandbox``)
     - Transfers workspace files, checks liveness, and clears episode state
   * - ``Sandbox.to_config()``
     - Optional
     - Serializes custom ``__init__`` fields so ``clone()`` and ``EnvPool`` preserve them

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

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
       """Example Sandbox backed by CoW host workspaces."""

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

Call Flow
~~~~~~~~~

1. ``SandboxRegistry.resolve(manifest, override=PrefixSandbox())`` calls ``probe()`` and clones the typed blueprint.
2. When a caller enters ``await pool.acquire()`` (or standalone ``async with PrefixSandbox() as sb:``), RLinf calls ``start()`` to allocate the workspace and start the sandbox.
3. Session methods delegate to ``exec()`` and file methods, and ``session.fork(n)`` clones the blueprint and calls ``start()`` with the parent ``base_workdir``.
4. Leaving the context manager calls ``close()`` idempotently.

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

- Serve and isolate environments from the CLI in :doc:`../guides/env_pool`.
- Review the unified pool and sandbox model in :doc:`../concepts/env_pool`.
- Wrap a full in-tree physics simulator in :doc:`new_env`.

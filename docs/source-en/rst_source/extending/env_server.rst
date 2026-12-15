Custom Environments and Sandboxes
=================================

Add a custom Python environment, register it out of tree with zero repository edits, plug in a new pure-Python ``Sandbox`` backend, or connect an external OpenEnv server. Everything runs behind ``EnvServer`` and ``EnvClient`` over :doc:`../concepts/http_transport`.

.. list-table::
   :header-rows: 1
   :widths: 26 32 42

   * - Component
     - Extension Point
     - Role
   * - Single-instance or batched env
     - ``Env`` / ``VectorEnv`` + ``@register_env``
     - Task reset/step logic and public methods served by ``EnvServer``
   * - Out-of-tree env package
     - ``manifest.yaml`` or ``RLINF_EXT_MODULE``
     - Install under ``--dir`` or register dynamically without forking RLinf
   * - Custom isolation backend
     - ``Sandbox`` + ``@SandboxRegistry.register``
     - Host capability probing, isolated ``exec``, file I/O, and reset lifecycle
   * - External OpenEnv server
     - ``OpenEnvAdapter`` + ``openenv.yaml``
     - Speak plain JSON ``/reset``, ``/step``, ``/state``, and ``/mcp``

Custom Environments (``Env`` and ``VectorEnv``)
-----------------------------------------------

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Method or Attribute
     - Required
     - Role
   * - ``reset(*, seed, options)``
     - Yes
     - Reset episode state and return ``(observation, info)``.
   * - ``step(action)``
     - Yes
     - Advance one step and return ``(obs, reward, terminated, truncated, info)`` (or custom dict for specialized workers).
   * - ``evaluate(sample)``
     - Optional
     - Grade an episode and return a float or ``EvalResult``.
   * - ``physical`` and ``hold()``
     - Optional
     - Set ``physical = True`` on robot tasks so ``EnvServer`` calls ``hold()`` on faults or lease expiry.
   * - Any public method
     - Optional
     - Automatically added to ``EnvServer``'s RPC whitelist and callable directly on ``EnvClient``.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Subclass ``Env`` (for single-instance tasks) or ``VectorEnv`` (for batched simulators) and decorate with ``@register_env`` so CLI and YAML configs can resolve it by name:

.. code-block:: python

   from rlinf.envs import Env, EvalResult, register_env


   @register_env("grid_goal", mode="session", sandbox="venv")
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

To register an environment from your own repository without forking RLinf, use any of three mechanisms:

- Export ``RLINF_EXT_MODULE=my_pkg.rlinf_ext`` pointing to a module with a ``register()`` function.
- Declare a ``[project.entry-points."rlinf.envs"]`` entry point in your Python package.
- Ship a ``manifest.yaml`` alongside your package and install it with ``rlinf env install ./my_env --dir ./.rlinf``:

.. code-block:: yaml

   name: grid_goal
   mode: session
   sandbox: venv
   loader: "my_pkg.grid_env:GridGoalEnv"
   deps:
     - "numpy>=1.26"
   verify_import: "my_pkg.grid_env"

Once installed or registered, serve it by name from Python (``EnvServer.from_name("grid_goal", dir="./.rlinf")``) or select ``env.train.env_type: grid_goal`` in your training YAML.

Call Flow
~~~~~~~~~

1. ``EnvServer`` manages a fixed-capacity pool of slots (sized by ``num_envs`` for single-instance tasks or ``num_slots`` for batched ``VectorEnv`` simulators), scans public methods on the instance and any server-side wrappers, and serves them over ``HTTPServer``.
2. ``EnvClient`` fetches ``GET /health`` once on ``connect()``, caches static metadata and the method whitelist, and negotiates the fastest shared transport (``connection`` with PyTorch, ``ws-stream`` without).
3. ``reset()``, ``step()``, ``evaluate()``, and forwarded public methods like ``env.set_goal(8)`` execute on the owning slot's dedicated worker thread and return zero-pickle results.
4. ``close()`` sends ``POST /release`` immediately, freeing the slot for the next episode.

Custom Sandbox Backends (``Sandbox``)
-------------------------------------

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Method
     - Required
     - Role
   * - ``probe()``
     - Yes
     - Inspect host capabilities and return ``SandboxCapabilities`` (fail fast when unavailable).
   * - ``start(manifest, lease)``
     - Yes
     - Transition an unstarted blueprint into a running instance and populate ``endpoints`` if applicable.
   * - ``exec(command, ...)``
     - Yes
     - Execute a command inside the isolated environment and return ``ExecResult``.
   * - ``put_file`` / ``get_file``
     - Yes
     - Transfer raw bytes relative to the workspace root with path-traversal protection.
   * - ``health`` / ``reset`` / ``close``
     - Yes
     - Report liveness, clear transient state, and release resources idempotently.
   * - ``pause`` / ``resume``
     - Optional
     - Suspend and resume execution between rollout and actor updates.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Subclass ``LocalWorkspaceSandbox`` (when reusing a local host workspace with copy-on-write helpers) or ``Sandbox`` directly and register under a type name:

.. code-block:: python

   from rlinf.envs.sandbox import (
       ExecResult,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
       SandboxRegistry,
   )


   @SandboxRegistry.register("echo_sandbox")
   class EchoSandbox(LocalWorkspaceSandbox):
       name = "echo_sandbox"

       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(isolation="none", supports_fork=True, available=True)

       async def start(self, manifest=None, lease=None):
           self._require_unstarted()
           resolved = self._resolve_lease(manifest, lease)
           self._init_local_workspace(resolved)
           return self

       async def exec(self, command, *, timeout_s=30.0, cwd=None, env=None) -> ExecResult:
           self._require_alive()
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

Once registered (in-process, via ``RLINF_EXT_MODULE``, or through a ``[project.entry-points."rlinf.sandboxes"]`` entry point), ``sandboxes: {demo: {type: echo_sandbox}}`` in YAML and ``SandboxRegistry.get("echo_sandbox")()`` in Python resolve the new backend automatically.

Call Flow
~~~~~~~~~

1. ``SandboxRegistry.resolve()`` clones the unstarted blueprint and runs ``probe()`` before any slot starts.
2. ``EnvServer`` starts standby or per-lease instances via ``await sandbox.start(manifest, lease)``.
3. ``EnvClient.exec()``, ``put_file()``, ``get_file()``, and ``fork()`` delegate to the bound sandbox instance.
4. On lease release or server shutdown, ``EnvServer`` resets healthy instances back into the warm pool or calls ``await sandbox.close()``.

Connecting OpenEnv Servers
--------------------------

``OpenEnvAdapter`` parses ``openenv.yaml`` manifests for ``rlinf env install`` and speaks plain JSON to any server implementing the OpenEnv ``/reset``, ``/step``, and ``/state`` routes (including ``EnvServer`` itself), as well as ``/mcp`` on MCP-enabled OpenEnv servers:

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

Run this standalone Python command on CPU (no GPU, PyTorch, or Ray required) to verify end-to-end serving, transparent RPC forwarding, and episode forking:

.. code-block:: bash

   python3 -c '
   import asyncio
   from rlinf.envs import Env, EnvServer

   class CheckEnv(Env):
       def __init__(self): self.v = 0
       def reset(self, *, seed=None, options=None):
           self.v = int(seed or 0); return {"v": self.v}, {}
       def step(self, action):
           self.v += int(action); return {"v": self.v}, float(self.v), False, False, {}
       def scale(self, k: int) -> int:
           self.v *= int(k); return self.v

   async def main():
       async with EnvServer(CheckEnv, num_envs=4) as srv:
           async with srv.client() as c:
               obs, _ = await c.reset(seed=3)
               assert obs == {"v": 3} and await c.scale(2) == 6
               b0, b1 = await c.fork(2)
               o0, *_ = await b0.step(1)
               o1, *_ = await b1.step(10)
               assert o0 == {"v": 7} and o1 == {"v": 16}
               await b0.close(); await b1.close()
       print("EnvServer local verification passed")

   asyncio.run(main())
   '

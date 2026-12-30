Sandbox Backend
===============

Implement a custom ``Sandbox`` backend when you need an isolation runtime beyond RLinf's built-in process, local workspace, OS sandbox, and container backends—for example a microVM, Kubernetes pod, or remote execution service. If you only want to configure built-in sandboxes in YAML, see :doc:`../guides/env_server`.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Item
     - Details
   * - Base class
     - ``Sandbox`` (or ``LocalWorkspaceSandbox`` when reusing a local host workspace)
   * - Registration
     - ``@SandboxRegistry.register("<name>")``
   * - Out-of-tree loading
     - ``RLINF_EXT_MODULE`` or ``[project.entry-points."rlinf.sandboxes"]``
   * - Config selector
     - ``sandboxes.<alias>.type: <name>`` in Hydra YAML

Interfaces to Implement
-----------------------

Return a ``SandboxCapabilities`` report from ``probe()`` to declare whether your backend supports injected command and file execution (``supports_exec``), full environment hosting (``supports_env_host``), or both:

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Method
     - Required
     - Role
   * - ``probe()``
     - Yes
     - Check host prerequisites and return ``SandboxCapabilities`` (including ``supports_exec`` and ``supports_env_host``) so missing runtimes fail fast.
   * - ``start(manifest, spec)``
     - Yes
     - Start a sandbox instance from its configuration (``manifest``) and launch specification (``spec``).
   * - ``health`` / ``close``
     - Yes
     - Check liveness and release resources idempotently.
   * - ``exec`` / ``put_file`` / ``get_file`` / ``reset``
     - If ``supports_exec``
     - Run commands, transfer files relative to the workspace root (rejecting path escapes), and wipe episode files between runs.
   * - ``host_env(env_fn, ...)``
     - If ``supports_env_host``
     - Launch an entire ``Env`` or ``VectorEnv`` inside the sandbox and return its proxy handle (see ``ProcessSandbox``).
   * - ``pause`` / ``resume``
     - Optional
     - Suspend and resume the runtime between rollout and training updates.
   * - ``endpoints`` / ``is_recyclable()``
     - Optional
     - Populate ``self.endpoints`` (``{port_name: host:port}``) when exposing ``ports``, and return ``False`` from ``is_recyclable()`` when dirty service instances must close instead of returning to the warm pool.

Implementation Example
----------------------

If your backend runs command and file tasks on the local host, subclass ``LocalWorkspaceSandbox`` to reuse workspace setup, ``start``, file I/O, and copy-on-write cloning; you only implement ``probe`` and ``exec``. For remote, VM-based, or hosting-only runtimes, subclass ``Sandbox`` directly and implement the matching methods.

.. code-block:: python

   from rlinf.envs.sandbox import (
       ExecResult,
       IsolationLevel,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
       SandboxRegistry,
   )


   @SandboxRegistry.register("echo_sandbox")
   class EchoSandbox(LocalWorkspaceSandbox):
       name = "echo_sandbox"

       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(
               isolation=IsolationLevel.NONE, available=True
           )

       async def exec(self, command, *, timeout_s=None, cwd=None, env=None) -> ExecResult:
           if not self.is_alive:
               raise RuntimeError("EchoSandbox is not running.")
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

Call Flow
---------

1. Before starting any environment instance, RLinf calls ``probe()`` to confirm host support and check mode compatibility.
2. For injected-sandbox environments (``AgentEnv`` or ``SandboxedEnv``), ``EnvServer`` calls ``start(manifest, spec)`` and binds the sandbox handle(s) before initialization.
3. For environment-hosting sandboxes (such as ``ProcessSandbox``), ``EnvServer`` calls ``host_env(env_fn, ...)`` to run the whole ``Env`` or ``VectorEnv`` inside the sandbox.
4. When a session ends or the server exits, ``EnvServer`` resets healthy recyclable sandboxes back to the warm pool or closes them.

Register and Configure
----------------------

To expose a custom sandbox outside the RLinf repository, load the module with ``RLINF_EXT_MODULE=<your_pkg.module>`` or publish a ``[project.entry-points."rlinf.sandboxes"]`` entry point in ``pyproject.toml``.

Once registered, select your sandbox in Hydra YAML:

.. code-block:: yaml

   sandboxes:
     demo:
       type: echo_sandbox

   env:
     train:
       env_type: shell
       sandbox: demo

Then start a server with ``rlinf env serve --config <your_config.yaml> --split train`` (or pass your sandbox instance directly to ``EnvClient.launch("shell", sandbox=EchoSandbox())`` in Python).

Local CPU Verification
----------------------

Run this standalone Python command on CPU (no GPU, PyTorch, or Ray required) to verify probing, file I/O, command execution, reset, and cleanup:

.. code-block:: bash

   python3 -c '
   import asyncio
   from rlinf.envs.sandbox import (
       ExecResult,
       IsolationLevel,
       LocalWorkspaceSandbox,
       SandboxCapabilities,
       SandboxRegistry,
   )

   @SandboxRegistry.register("echo_sandbox")
   class EchoSandbox(LocalWorkspaceSandbox):
       name = "echo_sandbox"
       @classmethod
       def probe(cls) -> SandboxCapabilities:
           return SandboxCapabilities(isolation=IsolationLevel.NONE, available=True)
       async def exec(self, command, *, timeout_s=None, cwd=None, env=None) -> ExecResult:
           if not self.is_alive:
               raise RuntimeError("EchoSandbox is not running.")
           text = command if isinstance(command, str) else " ".join(command)
           return ExecResult(exit_code=0, stdout=f"echo: {text}\n", stderr="")

   async def main():
       sb_cls = SandboxRegistry.get("echo_sandbox")
       assert sb_cls.probe().available
       async with sb_cls() as sb:
           await sb.put_file("note.txt", b"hello")
           assert await sb.get_file("note.txt") == b"hello"
           res = await sb.exec(["ping"])
           assert res.exit_code == 0 and res.stdout.strip() == "echo: ping"
           await sb.reset()
       print("Sandbox backend check passed")

   asyncio.run(main())
   '

Env Pool and Sandboxes
======================

RLinf's environment layer gives embodied simulators and agentic sandboxes one pool interface, one isolated installation layout, and one pre-warmed HTTP serving path. You can run environments embedded inside training workers, distributed across a Ray cluster, or standalone as a Python library.

One Pool for Vector and Session Workloads
-----------------------------------------

Embodied RL steps hundreds of parallel physics simulations in lockstep, whereas agentic RL leases independent sandboxes, runs shell commands or tool calls, and forks workspaces for multi-rollout trees. Running those two workloads through separate stacks duplicates lifecycle, scaling, and installation code.

In RLinf, a single pool abstraction (EnvPool) handles both workloads. Each environment declares a manifest (EnvManifest) with its interaction mode (``"vector"`` or ``"session"``), default sandbox backend, and resource quotas. Built-in embodied simulators default to vector mode, and RLinf's env workers drive them through the same pool.

When you drive an embodied simulator locally through the synchronous view (``pool.sync()``), the simulator initializes and steps directly on the calling thread. That preserves thread-local GPU, EGL, MuJoCo, and ROS contexts with no extra event-loop hops. Attaching to a remote ``endpoint`` routes calls over RLinf's binary HTTP transport, while session environments issue concurrent leases through the same pool API.

Standalone Library Usage
------------------------

The snippet below acquires an isolated sandbox session, writes a file, runs a command, forks two independent child workspaces, and releases all resources on exit:

.. code-block:: python

   import asyncio
   from rlinf.envs import EnvPool, VenvSandbox


   async def main() -> None:
       async with EnvPool("python_sandbox", num_envs=4, sandbox=VenvSandbox()) as pool:
           async with await pool.acquire(task={"id": "demo"}) as session:
               await session.put_file("hello.txt", b"world")
               result = await session.step({"cmd": "cat hello.txt"})
               print(result.observation["stdout"])

               children = await session.fork(2)
               for child in children:
                   await child.close()


   asyncio.run(main())

The caller interacts only with the pool and its session handle. Switching the ``sandbox`` argument from VenvSandbox to ContainerSandbox, or passing ``endpoint="http://127.0.0.1:19190"``, changes isolation or placement without altering the loop.

Sandboxes and the Guest Daemon
------------------------------

Different workloads need different isolation boundaries. RLinf models each isolation backend as a typed Sandbox class (VenvSandbox, NonoSandbox, BwrapSandbox, and ContainerSandbox) that holds both the configuration blueprint and the running instance lifecycle. You can start a sandbox directly in an async context manager, pass an unstarted blueprint to EnvPool, or declare named sandboxes under top-level ``sandboxes:`` in YAML and reference them from ``env.train.sandbox``. RLinf checks host support up front and fails fast if the requested isolation backend is unavailable.

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - Sandbox
     - Isolation Boundary
     - Typical Use
   * - ``venv``
     - Subprocess + isolated directory
     - Local debugging, CPU simulators, fast Python sandboxes
   * - ``nono``
     - OS kernel sandbox (Landlock / Seatbelt)
     - Low-overhead untrusted code execution on Linux or macOS
   * - ``bwrap``
     - Linux user and mount namespaces
     - Filesystem-isolated sandboxes without a container daemon
   * - ``container``
     - Docker / Podman container (``--network none``)
     - Full filesystem, process, and network isolation for agentic tasks

For containers, RLinf bind-mounts a small Rust daemon (``rlinf-envd``, compiled statically against musl when the Linux musl target is installed, or host-linked otherwise) read-only into unmodified user images. The daemon runs commands, transfers files, and resets workspaces over a Unix socket, with no Python runtime required inside the container. When a session calls ``fork(n)``, the sandbox clones the workspace copy-on-write (reflink where supported, falling back to a full copy) so sibling rollouts diverge without modifying the parent state.

Pre-Warmed Serving and Cluster Distribution
-------------------------------------------

To keep slow simulators alive across training runs, the resident environment server (EnvServer) exposes any pool over HTTP and reads the environment config directly from a Hydra training YAML. Standard HTTP clients can call its routes with plain JSON, while RLinf clients negotiate the fastest binary data plane automatically.

When an environment pool spans multiple nodes, passing an RLinf ``Cluster`` to the pool shards slots across Ray workers through the same API. Training workers, standalone scripts, and resident servers all share that scheduling layer.

Where to Go Next
----------------

- Install isolated environments and launch a pre-warmed server in :doc:`../guides/env_pool`.
- See how pre-warmed serving moves tensors over HTTP without ``pickle`` in :doc:`http_transport`.
- Register a custom environment or write a custom sandbox in :doc:`../extending/env_pool`.

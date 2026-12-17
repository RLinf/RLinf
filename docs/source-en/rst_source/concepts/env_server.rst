Environment Server and Sandboxes
================================

Reinforcement learning workloads mix physics simulators, physical robots, and interactive coding or shell environments that rarely share compatible Python packages or isolation boundaries. Packing them into the training virtual environment causes dependency conflicts, while rebuilding simulators on every run wastes minutes of startup time and leaves agent tasks without a container or OS sandbox.

RLinf separates environment hosting from training through two components: a client-server runtime (``EnvServer`` and ``EnvClient``) layered directly on :doc:`http_transport`, and a pluggable pure-Python ``Sandbox`` layer. This page explains how the runtime moves tensors and control messages over the shared HTTP transport, how sandboxes isolate workloads, and how leases coordinate concurrent rollouts across one process or a Ray cluster.

Client-Server Runtime Over HTTP Transport
-----------------------------------------

Every environment in RLinf—whether a batched GPU simulator, a single-instance Python task, or an isolated coding sandbox—runs behind ``EnvServer`` and is driven through ``EnvClient`` (or its blocking wrapper ``client.sync()``).

``EnvServer`` builds on ``rlinf.scheduler``'s HTTP gateway instead of adding a parallel RPC stack. When both client and server run with PyTorch, the client automatically upgrades its first HTTP call to a direct 2-rank connection: shared memory for local CPU tensors, CUDA IPC on the same GPU, CCL across GPUs or nodes, and TCP streams for remote CPU payloads. When either side runs in a lightweight Python environment without PyTorch or Ray, the same client negotiates binary WebSocket frames (``ws-stream``) with zero pickle, while plain JSON tools and OpenEnv clients keep working against the same ``http://host:port`` routes.

The example below serves a single-instance environment class directly as a standalone library, invokes a custom method on the remote instance, and forks two independent branches from one state:

.. code-block:: python

   import asyncio
   from rlinf.envs import Env, EnvServer


   class CounterEnv(Env):
       def __init__(self) -> None:
           self.pos = 0

       def reset(self, *, seed=None, options=None):
           self.pos = int(seed or 0)
           return {"pos": self.pos}, {}

       def step(self, action):
           self.pos += int(action)
           return {"pos": self.pos}, float(self.pos), False, False, {}

       def jump_to(self, target: int) -> int:
           self.pos = int(target)
           return self.pos


   async def main() -> None:
       async with EnvServer(CounterEnv, num_envs=4) as server:
           async with server.client() as env:
               obs, _ = await env.reset(seed=10)
               await env.jump_to(25)
               b0, b1 = await env.fork(2)
               obs0, *_ = await b0.step(1)
               obs1, *_ = await b1.step(10)
               print(obs, obs0, obs1)
               await b0.close()
               await b1.close()


   asyncio.run(main())

Passing a Python class or zero-arg factory to ``EnvServer`` starts immediately without registering a name. To serve an installed or registered environment from an isolated ``--dir`` virtual environment, call ``EnvServer.from_name(...)`` or ``EnvServer.from_yaml(...)``; when the target interpreter differs from the caller's Python, the server spawns that interpreter directly and hands clients the child URL so the parent never proxies traffic.

Multi-Slot Hosting and Method Forwarding
----------------------------------------

Embodied training pipelines often run several simulator stages per GPU (``pipeline_stage_num > 1``) or spread shards across multiple nodes. Launching one process per stage duplicates CUDA contexts and GPU memory.

The server avoids that overhead by hosting multiple slots inside one process (``num_slots = stage_num``) sharing a single CUDA context and keeping recording, delay, and episode-collection wrappers right next to the simulator. In multi-node runs, ``EnvServer(..., cluster=cluster)`` starts one shard worker per node and exposes a single head URL whose ``/health`` response lists every global slot and its owning shard URL. Callers connect to that single URL, pick a stage with ``client.slot(i)``, and exchange tensors directly with the owning shard.

At startup, the server inspects the hosted environment and its server-side wrappers to build a validated whitelist of public callable methods served over ``POST /rpc``. Fine-grained controls such as resetting state IDs, observing tensors, or updating reset probabilities forward transparently as method calls on the client, while private methods starting with ``_`` return HTTP 403. Read-only metadata—environment count, device, static spec, and cooperative-stop support—is cached once during connection setup so attribute reads never trigger hidden network calls.

Pure-Python Sandboxes
---------------------

Agentic tasks and isolated simulators run inside a ``Sandbox`` subclass that moves through three explicit states: unstarted blueprint (serializable across Ray and YAML), running instance, and idempotently closed. Callers select a sandbox explicitly in Python or top-level YAML ``sandboxes:``; probing validates host support up front and fails fast when a binary, namespace capability, or container daemon is unavailable.

.. list-table::
   :header-rows: 1
   :widths: 22 14 26 38

   * - Sandbox
     - Level
     - Typical Workload
     - Isolation Mechanism
   * - ``VenvSandbox``
     - L0
     - Embodied simulators, trusted Python envs
     - Isolated ``--dir`` virtual environment and workspace directory
   * - ``ProcessSandbox``
     - L0
     - Multi-process simulators, GPU offload via process respawn
     - Subprocess worker group with scatter/gather RPC and state-snapshot respawn
   * - ``NonoSandbox``
     - L1
     - Code execution and shell tasks
     - OS capability sandbox (Landlock on Linux, Seatbelt on macOS)
   * - ``BwrapSandbox``
     - L1
     - Untrusted scripts and file tasks
     - Linux user, mount, and network namespaces via ``bubblewrap``
   * - ``ContainerSandbox``
     - L2
     - SWE-bench and custom OCI images
     - Native ``docker`` / ``podman`` exec with host bind-mounted ``/workspace`` I/O

Every built-in sandbox runs in pure Python. The container backend executes commands with native ``docker`` or ``podman`` CLI calls and reads or writes workspace files directly on the host bind mount, keeping path-traversal checks enforced at the workspace root.

Leases, Rollback, and RL Lifecycle
----------------------------------

Each client owns one lease backed by a single server-side capacity lock covering both dynamic ``reset()`` allocations and targeted ``slot(i)`` claims. This prevents deadlocks between batched and single-slot callers and guarantees atomic rollback: a rejected request or a failing initial reset releases every slot it touched before returning an error.

Clients send lightweight background heartbeats while holding an active lease and send ``POST /release`` immediately on close so resident servers become reusable right away. If a client crashes without closing, the server reaps the lease after its TTL expires and calls ``hold()`` automatically on physical robot environments marked ``physical = True``.

During training, RLinf coordinates rollout and update phases through four control primitives on the client:

- ``pause()`` and ``resume()`` trigger GPU simulator offload/onload or container pause/unpause between rollout and actor updates.
- ``prefetch()`` fills warm standby sandboxes ahead of the next rollout batch.
- ``fork(n)`` creates ``n`` independent client handles by cloning environment state or copy-on-write forking the workspace directory, supporting recursive branching for group-based rollouts.
- ``cancel_group(group_id)`` releases every active lease tagged with a given rollout group without disturbing other groups.

Where to Go Next
----------------

- Review the underlying zero-pickle transport and automatic SHM/IPC/CCL upgrades in :doc:`http_transport`.
- Follow :doc:`../guides/env_server` to install environments under ``--dir``, configure ``sandboxes:`` in YAML, and launch resident servers.
- Follow :doc:`../extending/env_server` to implement and register a custom environment or sandbox backend.
